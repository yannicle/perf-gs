// Native training loop for the PERF-GS live trainer (trainer.live.LiveTrainer).
//
// Python traces one training step (the list of compute dispatches with their arguments, resolved to
// shader offsets) and hands it to a Runner; Runner.run() then records and submits a block of steps
// with slang-rhi directly, with the GIL released the whole time. Only slang-rhi COM objects are
// touched in the loop (atomic refcounts): sgl objects created from Python carry a Python refcount,
// and every sgl ref<> copy would take the GIL.
//
// Per step the loop changes: the camera (uploaded into the camera buffer at the start of the
// command buffer), the target texture, and the "dynamic" scalars (learning rates, Adam bias
// corrections and step, extinction hardness, backward pixel phase), all given per step by Python.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>

#include <sgl/device/device.h>
#include <sgl/device/kernel.h>
#include <sgl/device/pipeline.h>
#include <sgl/device/resource.h>
#include <sgl/device/command.h>
#include <sgl/device/shader_cursor.h>
#include <sgl/device/shader_object.h>
#include <nanobind/stl/tuple.h>

#include <slang-rhi.h>

#include <cstring>
#include <deque>
#include <mutex>
#include <immintrin.h>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace {

enum LeafKind : int { DATA = 0, BUFFER = 1, TEXTURE = 2, DYN = 3, TARGET = 4, TARGET_DEPTH = 5 };
enum ScalarCode : int { F32 = 0, I32 = 1, U32 = 2, BOOL32 = 3 };

struct Leaf {
    rhi::ShaderOffset offset;
    int kind = DATA;
    std::vector<uint8_t> bytes;              // DATA
    Slang::ComPtr<rhi::IBuffer> buffer;      // BUFFER
    Slang::ComPtr<rhi::ITexture> texture;    // TEXTURE
    int slot = -1, scalar = F32;             // DYN
};

struct Op {
    Slang::ComPtr<rhi::IComputePipeline> pipeline;
    uint32_t group[3] = {1, 1, 1};           // thread group size
    uint32_t threads[3] = {0, 0, 0};         // direct dispatch: thread count
    bool indirect = false;
    Slang::ComPtr<rhi::IBuffer> args;        // indirect: argument buffer
    uint64_t args_offset = 0;
    std::vector<Leaf> leaves;
};

inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

void check(rhi::Result r, const char* what)
{
    if (SLANG_FAILED(r))
        throw std::runtime_error(std::string("pgs_native: ") + what + " failed (" + std::to_string(r) + ")");
}

class Runner {
public:
    explicit Runner(sgl::Device* device, int max_in_flight)
        : m_max_in_flight(max_in_flight)
    {
        m_device = device->rhi_device();
        m_queue = device->rhi_graphics_queue();
        rhi::FenceDesc fd{};
        check(m_device->createFence(fd, m_fence.writeRef()), "createFence");
    }

    // ---- trace ingest (GIL held)
    void clear() { m_ops.clear(); }

    int add_op(sgl::ComputeKernel* kernel, std::vector<uint32_t> threads, nb::object args_buffer, uint64_t args_offset)
    {
        Op op;
        sgl::ComputePipeline* p = kernel->pipeline();
        op.pipeline = p->rhi_pipeline();
        sgl::uint3 g = p->thread_group_size();
        op.group[0] = g.x; op.group[1] = g.y; op.group[2] = g.z;
        if (args_buffer.is_none()) {
            if (threads.size() != 3) throw std::runtime_error("pgs_native: thread count needs 3 values");
            for (int i = 0; i < 3; ++i) op.threads[i] = threads[i];
        } else {
            op.indirect = true;
            op.args = nb::cast<sgl::Buffer*>(args_buffer)->rhi_buffer();
            op.args_offset = args_offset;
        }
        m_ops.push_back(std::move(op));
        return int(m_ops.size()) - 1;
    }

    void add_data(int op, uint32_t uo, uint32_t bri, uint32_t bai, nb::bytes data)
    {
        Leaf l = leaf(uo, bri, bai, DATA);
        const uint8_t* d = static_cast<const uint8_t*>(data.data());
        l.bytes.assign(d, d + data.size());
        m_ops.at(op).leaves.push_back(std::move(l));
    }

    void add_buffer(int op, uint32_t uo, uint32_t bri, uint32_t bai, sgl::Buffer* b)
    {
        Leaf l = leaf(uo, bri, bai, BUFFER);
        l.buffer = b->rhi_buffer();
        m_ops.at(op).leaves.push_back(std::move(l));
    }

    void add_texture(int op, uint32_t uo, uint32_t bri, uint32_t bai, sgl::Texture* t)
    {
        Leaf l = leaf(uo, bri, bai, TEXTURE);
        l.texture = t->rhi_texture();
        m_ops.at(op).leaves.push_back(std::move(l));
    }

    void add_dyn(int op, uint32_t uo, uint32_t bri, uint32_t bai, int slot, int scalar)
    {
        Leaf l = leaf(uo, bri, bai, DYN);
        l.slot = slot; l.scalar = scalar;
        m_ops.at(op).leaves.push_back(std::move(l));
    }

    void add_target(int op, uint32_t uo, uint32_t bri, uint32_t bai)
    {
        m_ops.at(op).leaves.push_back(leaf(uo, bri, bai, TARGET));
    }

    void add_target_depth(int op, uint32_t uo, uint32_t bri, uint32_t bai)
    {
        m_ops.at(op).leaves.push_back(leaf(uo, bri, bai, TARGET_DEPTH));
    }

    void set_camera_buffer(sgl::Buffer* b) { m_camera = b->rhi_buffer(); }

    size_t op_count() const { return m_ops.size(); }

    // ---- the loop (GIL released)
    // cams: (n, cam_floats) float32 per step; tex: (n,) int32 index into `textures`; dyn: (n, slots) float64
    void run(nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> cams,
             nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> tex,
             std::vector<sgl::Texture*> textures,
             std::vector<sgl::Texture*> depth_textures,
             nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> dyn)
    {
        const size_t n = cams.shape(0), cam_floats = cams.shape(1), slots = dyn.shape(1);
        if (tex.shape(0) != n || dyn.shape(0) != n) throw std::runtime_error("pgs_native: plan arrays differ in length");
        if (!m_camera) throw std::runtime_error("pgs_native: no camera buffer");
        std::vector<Slang::ComPtr<rhi::ITexture>> tx;
        for (sgl::Texture* t : textures) tx.push_back(Slang::ComPtr<rhi::ITexture>(t->rhi_texture()));
        std::vector<Slang::ComPtr<rhi::ITexture>> dx;
        for (sgl::Texture* t : depth_textures) dx.push_back(Slang::ComPtr<rhi::ITexture>(t->rhi_texture()));
        bool wants_depth = false;
        for (const Op& op : m_ops)
            for (const Leaf& l : op.leaves) wants_depth = wants_depth || l.kind == TARGET_DEPTH;
        if (wants_depth && dx.size() != tx.size()) throw std::runtime_error("pgs_native: one target depth texture per target needed");
        for (size_t i = 0; i < n; ++i)
            if (tex(i) < 0 || size_t(tex(i)) >= tx.size()) throw std::runtime_error("pgs_native: texture index out of range");
        for (const Op& op : m_ops)
            for (const Leaf& l : op.leaves)
                if (l.kind == DYN && (l.slot < 0 || size_t(l.slot) >= slots)) throw std::runtime_error("pgs_native: dynamic slot out of range");

        const float* cam = cams.data();
        const int32_t* ti = tex.data();
        const double* dv = dyn.data();
        nb::gil_scoped_release nogil;
        for (size_t i = 0; i < n; ++i) {
            throttle(m_max_in_flight - 1);
            Slang::ComPtr<rhi::ICommandEncoder> enc;
            check(m_queue->createCommandEncoder(enc.writeRef()), "createCommandEncoder");
            check(enc->uploadBufferData(m_camera, 0, cam_floats * sizeof(float), cam + i * cam_floats), "uploadBufferData");
            rhi::ITexture* target = tx[ti[i]];
            rhi::ITexture* target_depth = wants_depth ? dx[ti[i]].get() : nullptr;
            const double* d = dv + i * slots;
            for (const Op& op : m_ops)
                record(enc, op, target, target_depth, d);
            Slang::ComPtr<rhi::ICommandBuffer> cb;
            check(enc->finish(cb.writeRef()), "finish");
            submit(cb);
        }
    }

    // Wait until every submit of this runner has finished (GIL released).
    void wait()
    {
        nb::gil_scoped_release nogil;
        throttle(0);
    }

    uint64_t submitted() const { return m_value; }

private:
    static Leaf leaf(uint32_t uo, uint32_t bri, uint32_t bai, int kind)
    {
        Leaf l;
        l.offset.uniformOffset = uo; l.offset.bindingRangeIndex = bri; l.offset.bindingArrayIndex = bai;
        l.kind = kind;
        return l;
    }

    static void write_dyn(rhi::IShaderObject* ep, const Leaf& l, double v)
    {
        uint32_t raw;
        switch (l.scalar) {
        case F32: { float f = float(v); std::memcpy(&raw, &f, 4); break; }
        case I32: { int32_t x = int32_t(v); std::memcpy(&raw, &x, 4); break; }
        case U32: { raw = uint32_t(v); break; }
        default: raw = v != 0.0 ? 1u : 0u;
        }
        check(ep->setData(l.offset, &raw, 4), "setData (dynamic)");
    }

    void record(rhi::ICommandEncoder* enc, const Op& op, rhi::ITexture* target, rhi::ITexture* target_depth, const double* d)
    {
        rhi::IComputePassEncoder* pass = enc->beginComputePass();
        rhi::IShaderObject* root = pass->bindPipeline(op.pipeline);
        Slang::ComPtr<rhi::IShaderObject> ep;
        check(root->getEntryPoint(0, ep.writeRef()), "getEntryPoint");
        for (const Leaf& l : op.leaves) {
            switch (l.kind) {
            case DATA: check(ep->setData(l.offset, l.bytes.data(), l.bytes.size()), "setData"); break;
            case BUFFER: check(ep->setBinding(l.offset, rhi::Binding(l.buffer.get())), "setBinding (buffer)"); break;
            case TEXTURE: check(ep->setBinding(l.offset, rhi::Binding(l.texture.get())), "setBinding (texture)"); break;
            case TARGET: check(ep->setBinding(l.offset, rhi::Binding(target)), "setBinding (target)"); break;
            case TARGET_DEPTH: check(ep->setBinding(l.offset, rhi::Binding(target_depth)), "setBinding (target depth)"); break;
            case DYN: write_dyn(ep, l, d[l.slot]); break;
            }
        }
        if (op.indirect)
            pass->dispatchComputeIndirect(rhi::BufferOffsetPair(op.args.get(), op.args_offset));
        else
            pass->dispatchCompute(div_up(op.threads[0], op.group[0]), div_up(op.threads[1], op.group[1]),
                                  div_up(op.threads[2], op.group[2]));
        pass->end();
    }

    void submit(rhi::ICommandBuffer* cb)
    {
        uint64_t value = ++m_value;
        rhi::IFence* fence = m_fence.get();
        rhi::SubmitDesc sd{};
        sd.commandBuffers = &cb; sd.commandBufferCount = 1;
        sd.signalFences = &fence; sd.signalFenceValues = &value; sd.signalFenceCount = 1;
        check(m_queue->submit(sd), "submit");
        m_in_flight.push_back(value);
    }

    // Block until at most `keep` submits of this runner are still in flight.
    void throttle(int keep)
    {
        while (int(m_in_flight.size()) > keep) {
            uint64_t v = m_in_flight.front();
            m_in_flight.pop_front();
            rhi::IFence* fence = m_fence.get();
            check(m_device->waitForFences(1, &fence, &v, true, ~uint64_t(0)), "waitForFences");
        }
    }

    Slang::ComPtr<rhi::IDevice> m_device;
    Slang::ComPtr<rhi::ICommandQueue> m_queue;
    Slang::ComPtr<rhi::IFence> m_fence;
    Slang::ComPtr<rhi::IBuffer> m_camera;
    std::vector<Op> m_ops;
    std::deque<uint64_t> m_in_flight;
    uint64_t m_value = 0;
    int m_max_in_flight;
};

} // namespace

namespace {
// Shader offset and type of an entry-point argument (path: field names), via a throwaway pass (GIL held).
// Returns (uniform_offset, binding_range_index, binding_array_index, type kind, scalar type, element count, size).
std::tuple<uint32_t, uint32_t, uint32_t, int, int, uint32_t, size_t> resolve(sgl::Device* device, sgl::ComputeKernel* kernel,
                                                                              std::vector<std::string> path)
{
    sgl::ref<sgl::CommandEncoder> enc = device->create_command_encoder();
    sgl::ref<sgl::ComputePassEncoder> pass = enc->begin_compute_pass();
    sgl::ShaderObject* root = pass->bind_pipeline(kernel->pipeline());
    sgl::ShaderCursor c = sgl::ShaderCursor(root).find_entry_point(0);
    for (const std::string& name : path) {
        c = c.find_field(name);
        if (!c.is_valid()) { pass->end(); throw std::runtime_error("pgs_native: no argument field '" + name + "'"); }
    }
    slang::TypeLayoutReflection* tl = c.slang_type_layout();
    slang::TypeReflection* t = tl->getType();
    int kind = int(t->getKind()), scalar = 0;
    uint32_t count = 1;
    if (t->getKind() == slang::TypeReflection::Kind::Scalar) scalar = int(t->getScalarType());
    else if (t->getKind() == slang::TypeReflection::Kind::Vector) { scalar = int(t->getElementType()->getScalarType()); count = uint32_t(t->getElementCount()); }
    sgl::ShaderOffset o = c.offset();
    size_t size = tl->getSize();
    pass->end();
    return {o.uniform_offset, o.binding_range_index, o.binding_array_index, kind, scalar, count, size};
}
}

namespace {
// Copy out of uncached (write-combining) mapped memory: streaming loads (MOVNTDQA) fetch whole lines, a plain memcpy is ~0.6 GB/s.
__attribute__((target("sse4.1"))) void copy_from_uncached(uint8_t* dst, const uint8_t* src, size_t n)
{
    size_t i = 0;
    while (i < n && (reinterpret_cast<uintptr_t>(src + i) & 15)) { dst[i] = src[i]; ++i; }
    for (; i + 64 <= n; i += 64) {
        __m128i a = _mm_stream_load_si128((__m128i*)(src + i)), b = _mm_stream_load_si128((__m128i*)(src + i + 16));
        __m128i c = _mm_stream_load_si128((__m128i*)(src + i + 32)), d = _mm_stream_load_si128((__m128i*)(src + i + 48));
        _mm_storeu_si128((__m128i*)(dst + i), a); _mm_storeu_si128((__m128i*)(dst + i + 16), b);
        _mm_storeu_si128((__m128i*)(dst + i + 32), c); _mm_storeu_si128((__m128i*)(dst + i + 48), d);
    }
    for (; i < n; ++i) dst[i] = src[i];
}

// The same over several threads (uncached reads are bound by the outstanding requests per core).
void copy_from_uncached_mt(uint8_t* dst, const uint8_t* src, size_t n)
{
    const size_t chunk = 4 << 20;
    int t = int(std::min<size_t>(8, (n + chunk - 1) / chunk));
    if (t <= 1) { copy_from_uncached(dst, src, n); return; }
    size_t per = (n / t + 63) / 64 * 64;
    std::vector<std::thread> th;
    for (int k = 1; k < t; ++k) {
        size_t b = per * k, e = std::min(n, b + per);
        if (b < e) th.emplace_back(copy_from_uncached, dst + b, src + b, e - b);
    }
    copy_from_uncached(dst, src, std::min(n, per));
    for (auto& x : th) x.join();
}

// Fast readback of a device-local buffer range into a numpy array: GPU copy into a host-readable staging buffer kept here,
// wait, map, memcpy, all with the GIL released (slangpy's to_numpy reads at ~0.3 GB/s and holds the GIL).
class Downloader {
public:
    explicit Downloader(sgl::Device* device)
    {
        m_device = device->rhi_device();
        m_queue = device->rhi_graphics_queue();
    }

    void download(sgl::Buffer* src, uint64_t src_offset, nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> out)
    {
        const uint64_t size = out.shape(0);
        if (src_offset + size > src->size()) throw std::runtime_error("pgs_native: download range beyond the buffer");
        if (size == 0) return;
        Slang::ComPtr<rhi::IBuffer> sb(src->rhi_buffer());
        uint8_t* dst = out.data();
        nb::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_capacity < size) {
            rhi::BufferDesc bd{};
            bd.size = size; bd.memoryType = rhi::MemoryType::ReadBack; bd.usage = rhi::BufferUsage::CopyDestination;
            m_staging = nullptr;
            check(m_device->createBuffer(bd, nullptr, m_staging.writeRef()), "createBuffer (staging)");
            m_capacity = size;
        }
        Slang::ComPtr<rhi::ICommandEncoder> enc;
        check(m_queue->createCommandEncoder(enc.writeRef()), "createCommandEncoder");
        enc->copyBuffer(m_staging, 0, sb, src_offset, size);
        Slang::ComPtr<rhi::ICommandBuffer> cb;
        check(enc->finish(cb.writeRef()), "finish");
        rhi::ICommandBuffer* cbp = cb.get();
        rhi::SubmitDesc sd{};
        sd.commandBuffers = &cbp; sd.commandBufferCount = 1;
        check(m_queue->submit(sd), "submit");
        check(m_queue->waitOnHost(), "waitOnHost");
        void* p = nullptr;
        check(m_device->mapBuffer(m_staging, rhi::CpuAccessMode::Read, &p), "mapBuffer");
        copy_from_uncached_mt(dst, static_cast<const uint8_t*>(p), size);
        m_device->unmapBuffer(m_staging);
    }

private:
    Slang::ComPtr<rhi::IDevice> m_device;
    Slang::ComPtr<rhi::ICommandQueue> m_queue;
    Slang::ComPtr<rhi::IBuffer> m_staging;
    uint64_t m_capacity = 0;
    std::mutex m_mutex;
};
}

NB_MODULE(pgs_native, m) {
    nb::class_<Downloader>(m, "Downloader")
        .def(nb::init<sgl::Device*>(), nb::arg("device"))
        .def("download", &Downloader::download, nb::arg("src"), nb::arg("src_offset"), nb::arg("out"),
             "out (uint8, 1-D) <- src[src_offset : src_offset + len(out)], GIL released");
    m.def("resolve", &resolve, nb::arg("device"), nb::arg("kernel"), nb::arg("path"));
    m.attr("KIND_SCALAR") = int(slang::TypeReflection::Kind::Scalar);
    m.attr("KIND_VECTOR") = int(slang::TypeReflection::Kind::Vector);
    m.attr("SCALAR_BOOL") = int(slang::TypeReflection::ScalarType::Bool);
    m.attr("SCALAR_INT32") = int(slang::TypeReflection::ScalarType::Int32);
    m.attr("SCALAR_UINT32") = int(slang::TypeReflection::ScalarType::UInt32);
    m.attr("SCALAR_FLOAT32") = int(slang::TypeReflection::ScalarType::Float32);
    m.attr("SCALAR_INT64") = int(slang::TypeReflection::ScalarType::Int64);
    m.attr("SCALAR_UINT64") = int(slang::TypeReflection::ScalarType::UInt64);
    m.attr("SCALAR_FLOAT16") = int(slang::TypeReflection::ScalarType::Float16);
    m.def("wait_for_submit", [](sgl::Device* dev, uint64_t id) {
        nb::gil_scoped_release nogil;
        dev->wait_for_submit(id);
    }, nb::arg("device"), nb::arg("id"), "Device.wait_for_submit without holding the GIL");
    m.def("wait_for_idle", [](sgl::Device* dev) {
        rhi::ICommandQueue* q = dev->rhi_graphics_queue();
        nb::gil_scoped_release nogil;
        if (q) q->waitOnHost();
    }, nb::arg("device"), "Device.wait_for_idle without holding the GIL");

    m.attr("F32") = int(F32); m.attr("I32") = int(I32); m.attr("U32") = int(U32); m.attr("BOOL32") = int(BOOL32);

    nb::class_<Runner>(m, "Runner")
        .def(nb::init<sgl::Device*, int>(), nb::arg("device"), nb::arg("max_in_flight") = 5)
        .def("clear", &Runner::clear)
        .def("add_op", &Runner::add_op, nb::arg("kernel"), nb::arg("threads"), nb::arg("args_buffer").none(), nb::arg("args_offset") = 0)
        .def("add_data", &Runner::add_data)
        .def("add_buffer", &Runner::add_buffer)
        .def("add_texture", &Runner::add_texture)
        .def("add_dyn", &Runner::add_dyn)
        .def("add_target", &Runner::add_target)
        .def("add_target_depth", &Runner::add_target_depth)
        .def("set_camera_buffer", &Runner::set_camera_buffer)
        .def("op_count", &Runner::op_count)
        .def("run", &Runner::run, nb::arg("cams"), nb::arg("tex"), nb::arg("textures"), nb::arg("depth_textures"), nb::arg("dyn"))
        .def("wait", &Runner::wait)
        .def_prop_ro("submitted", &Runner::submitted);
}
