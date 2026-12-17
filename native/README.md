# pgs_native

C++ helpers for the live trainer (`trainer.live.LiveTrainer(native=True)`, `trainer/native_step.py`):

- `Runner`: replays a traced training step (the ~57 compute dispatches) for a block of steps with slang-rhi, GIL released.
  Bit-identical to the Python steps. Only slang-rhi COM objects are touched in the loop: sgl objects made in Python carry a
  Python refcount, so every sgl `ref<>` copy would take the GIL.
- `wait_for_idle`, `wait_for_submit`: the device waits without the GIL (slangpy's keep it for the whole GPU wait).
- `resolve`: shader offset and type of a kernel argument.

It works on slangpy's own objects through nanobind's shared type registry, so it must be built against the exact slangpy
version in use (0.42.0: nanobind ABI v17) and link that wheel's `libsgl.so`.

## Build

Headers (not in the slangpy wheel, or incomplete there), into `deps/`:

    git clone --depth 1 --branch v0.42.0 https://github.com/shader-slang/slangpy.git deps/slangpy-src
    (cd deps/slangpy-src && git submodule update --init --depth 1 external/fmt external/nanobind external/nanothread \
        && cd external/nanobind && git submodule update --init --depth 1)
    git clone --depth 1 --filter=blob:none --sparse --branch v2026.5.2 https://github.com/shader-slang/slang.git deps/slang-src
    (cd deps/slang-src && git sparse-checkout set include)
    git clone --depth 1 --branch v1.4.321 https://github.com/KhronosGroup/Vulkan-Headers.git deps/vulkan-src

One build per Python version (the module name carries it; `native_step.py` looks in `build/` and `build310/`):

    SPY=$(python -c "import slangpy,os;print(os.path.dirname(slangpy.__file__))")
    cmake -S . -B build -DSLANGPY_DIR=$SPY -DPython_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

`gen/sgl/core/config.h` stands in for the header sgl generates at build time (Linux release build).
