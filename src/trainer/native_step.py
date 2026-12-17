# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Native training loop for LiveTrainer: Python traces one training step (the dispatch list),
``pgs_native.Runner`` (C++, slang-rhi) replays it for a block of steps with the GIL released.

Why: PERF-GS records ~60 dispatches per step in Python and waits for the GPU inside slangpy with the
GIL held, so other Python threads (in theta_live_splat.py: the stella feed, DA^2 depth) starve.

A trace is valid while the dispatch list and its static arguments stay the same: it is taken anew
at the start of every block, and a block ends before anything that changes them in Python
(densify / Morton swap buffers, a new SH band, the final phase's mip-filter ticks). What changes
from step to step inside a block is tagged at trace time and supplied per step by the plan:
the camera, the target texture, learning rates, Adam bias corrections and step, extinction
hardness and the backward pixel phase. ``verify`` traces two different steps and refuses to run
if any untagged argument differs between them.
"""

from __future__ import annotations

import contextlib
import os
import sys

import numpy as np
import slangpy as spy

from trainer.config.config import AdamLRs

_NATIVE_BASE = os.path.join(os.path.dirname(__file__), "..", "..", "native")
_NATIVE_DIRS = ([os.environ["PGS_NATIVE_DIR"]] if "PGS_NATIVE_DIR" in os.environ else
                [os.path.join(_NATIVE_BASE, "build"), os.path.join(_NATIVE_BASE, "build310")])   # one per Python version

# dynamic slots (columns of the per-step plan)
LR_MEAN, LR_SCALE, LR_ROT, LR_OPACITY, LR_COLOR, LR_SH, BC1, BC2, ADAM_STEP, HARDNESS, PIXEL_PHASE = range(11)
N_SLOTS = 11
_ADAM_NAMED = {("cfg", "bias_correction1"): BC1, ("cfg", "bias_correction2"): BC2, ("cfg", "step"): ADAM_STEP,
               ("bias_correction1",): BC1, ("bias_correction2",): BC2, ("step",): ADAM_STEP}
_BETA1, _BETA2 = 0.9, 0.999      # as trainer.backend.optimize.adam


def load_native():
    """The compiled module, or None (with the reason printed) if it is not built."""
    for d in _NATIVE_DIRS:
        if os.path.abspath(d) not in sys.path:
            sys.path.append(os.path.abspath(d))
    try:
        import pgs_native
        _install_nogil_waits(pgs_native)
        return pgs_native
    except ImportError as ex:
        print(f"[pgs native] not available ({ex}); training steps stay in Python")
        return None


def _storage(v):
    """NDBuffer views (also slangpy's native base class) bind as their underlying Buffer."""
    if isinstance(v, spy.slangpy.StridedBufferView):
        return v.storage
    return v


def _install_nogil_waits(native) -> None:
    """GpuRuntime's waits (queue idle, one submit) with the GIL released: slangpy's own keep it for the whole GPU wait,
    which stalls every other Python thread (process-wide; idempotent)."""
    from trainer.backend.compute.gpu import GpuRuntime, SubmitHandle
    if getattr(GpuRuntime, "_pgs_nogil", False):
        return

    def wait_for_submit(self, handle):
        native.wait_for_submit(self.device, handle.submit_id if isinstance(handle, SubmitHandle) else handle)

    def wait_for_idle(self):
        with self.gpu_lock:
            native.wait_for_idle(self.device)
    GpuRuntime.wait_for_submit, GpuRuntime.wait_for_idle, GpuRuntime._pgs_nogil = wait_for_submit, wait_for_idle, True


class _TagF(float):
    """A float argument whose value comes from plan column ``slot``."""


class _TagI(int):
    pass


def _tag(cls, value, slot):
    t = cls(value)
    t.slot = slot
    return t


class _TraceBatch:
    """Stands in for a CommandBatch: collects dispatches instead of encoding them."""

    def __init__(self) -> None:
        self.ops: list[tuple] = []

    @property
    def encoder(self):
        raise RuntimeError("native trace: the step used the command encoder directly")

    def dispatch(self, kernel, marker: str, **kwargs) -> None:
        threads = kwargs.pop("thread_count")
        self.ops.append((kernel, marker, [int(t) for t in threads], None, 0, kwargs))

    def dispatch_indirect(self, kernel, marker: str, args_buf, offset: int = 0, **kwargs) -> None:
        self.ops.append((kernel, marker, None, args_buf, int(offset), kwargs))

    @contextlib.contextmanager
    def marker_group(self, label: str):
        yield

    def finish(self):
        raise RuntimeError("native trace: a trace is never submitted")


class NativeStepper:
    """Owns the native Runner of one LiveTrainer."""

    _SCALAR_DTYPES = None

    def __init__(self, trainer, native) -> None:
        self.t, self.nat = trainer, native
        p = trainer.pipeline
        self.device = p.device
        self.runner = native.Runner(self.device, 5)
        self.runner.set_camera_buffer(p.rasterizer.camera_buffer)
        self._resolved: dict[tuple, tuple] = {}
        n = native
        self._dtypes = {n.SCALAR_FLOAT32: np.float32, n.SCALAR_INT32: np.int32, n.SCALAR_UINT32: np.uint32,
                        n.SCALAR_BOOL: np.uint32, n.SCALAR_INT64: np.int64, n.SCALAR_UINT64: np.uint64,
                        n.SCALAR_FLOAT16: np.float16}
        self._dyn_code = {n.SCALAR_FLOAT32: n.F32, n.SCALAR_INT32: n.I32, n.SCALAR_UINT32: n.U32, n.SCALAR_BOOL: n.BOOL32}
        self.verify = True       # check the first blocks' traces and every 50th (one extra trace each)
        self.blocks = 0

    # ------------------------------------------------------------------ trace
    def trace(self, step: int, view: int, lrs: AdamLRs, hardness: float, sh_degree: int, dens, ctx_cls) -> list[tuple]:
        """Record step ``step`` on view ``view`` into a dispatch list, with no GPU work and no host state change."""
        t, p = self.t, self.t.pipeline
        lr_t = AdamLRs(mean=_tag(_TagF, lrs.mean, LR_MEAN), scale=_tag(_TagF, lrs.scale, LR_SCALE),
                       rot=_tag(_TagF, lrs.rot, LR_ROT), opacity=_tag(_TagF, lrs.opacity, LR_OPACITY),
                       color=_tag(_TagF, lrs.color, LR_COLOR), sh_rest=_tag(_TagF, lrs.sh_rest, LR_SH))
        ctx = ctx_cls(hardness_value=_tag(_TagF, hardness, HARDNESS), sh_degree=int(sh_degree), densification_variables=dens)
        opt, bwd, ras = p.optimizer, p.backward, p.rasterizer
        saved = (opt.step_count, bwd._pixel_phase, p.targets.active, p.targets._pending, p.targets.active_depth,
                 p.extinction_hardness, p.active_sh_degree)
        batch = _TraceBatch()
        ras.upload_camera = lambda camera: None          # the plan uploads the camera
        try:
            p.set_extinction_hardness(hardness)
            p.set_active_sh_degree(sh_degree)
            p.targets.select(t.targets[view], depth=t.target_depth(view))
            with p.commands.attached(batch):
                p.record_forward(t.cams[view], ctx)
                p.record_loss(ctx)
                p.record_backward(ctx)
                p.regularizer.record()
                p.optimizer.record(lr_t, ctx.sh_degree)
        finally:
            del ras.upload_camera
            (opt.step_count, bwd._pixel_phase, p.targets.active, p.targets._pending, p.targets.active_depth,
             p.extinction_hardness, p.active_sh_degree) = saved
        target, target_depth = t.targets[view], t.target_depth(view)
        return [self._leaves(op, target, target_depth) for op in batch.ops]

    def _leaves(self, op, target, target_depth=None) -> tuple:
        kernel, marker, threads, args_buf, offset, kwargs = op
        out = []

        def walk(path, v):
            if isinstance(v, dict):
                for k, x in v.items():
                    walk(path + (k,), x)
                return
            slot = getattr(v, "slot", None)
            if slot is None and marker in ("adam", "adam_rest"):
                slot = _ADAM_NAMED.get(path)
            if slot is None and path[-1] == "pixel_phase":
                slot = PIXEL_PHASE
            v = _storage(v)
            if isinstance(v, spy.Texture):
                if v is target:
                    out.append((path, "target", None))
                elif target_depth is not None and v is target_depth:
                    out.append((path, "target_depth", None))
                else:
                    out.append((path, "tex", v))
            elif isinstance(v, spy.Buffer):
                out.append((path, "buf", v))
            elif slot is not None:
                out.append((path, "dyn", (slot, float(v))))
            else:
                out.append((path, "num", v))
        for k, v in kwargs.items():
            walk((k,), v)
        args_buf = _storage(args_buf)
        return kernel, marker, threads, args_buf, offset, out

    def _resolve(self, kernel, path):
        key = (id(kernel), path)
        r = self._resolved.get(key)
        if r is None:
            r = self._resolved[key] = self.nat.resolve(self.device, kernel, list(path))
        return r

    def _num_bytes(self, kernel, path, value) -> tuple[tuple, bytes]:
        uo, bri, bai, kind, scalar, count, size = r = self._resolve(kernel, path)
        if kind not in (self.nat.KIND_SCALAR, self.nat.KIND_VECTOR) or scalar not in self._dtypes:
            raise RuntimeError(f"native trace: argument {'.'.join(path)} has an unsupported type (kind {kind}, scalar {scalar})")
        if isinstance(value, (bool, int, float, np.integer, np.floating)):
            comps = [value]
        else:
            comps = [value[i] for i in range(len(value))]
        if len(comps) != count:
            raise RuntimeError(f"native trace: argument {'.'.join(path)}: {len(comps)} values for {count} components")
        data = np.array(comps, dtype=np.float64).astype(self._dtypes[scalar]).tobytes()
        if len(data) != size:
            raise RuntimeError(f"native trace: argument {'.'.join(path)}: {len(data)} bytes for a {size}-byte field")
        return r, data

    def load(self, ops) -> None:
        """Hand a trace to the runner."""
        R = self.runner
        R.clear()
        for kernel, marker, threads, args_buf, offset, leaves in ops:
            i = R.add_op(kernel, threads if threads is not None else [], args_buf, offset)
            for path, kind, v in leaves:
                if kind == "num":
                    (uo, bri, bai, *_), data = self._num_bytes(kernel, path, v)
                    R.add_data(i, uo, bri, bai, data)
                    continue
                uo, bri, bai, tkind, scalar, count, size = self._resolve(kernel, path)
                if kind == "buf":
                    R.add_buffer(i, uo, bri, bai, v)
                elif kind == "tex":
                    R.add_texture(i, uo, bri, bai, v)
                elif kind == "target":
                    R.add_target(i, uo, bri, bai)
                elif kind == "target_depth":
                    R.add_target_depth(i, uo, bri, bai)
                else:
                    if count != 1 or scalar not in self._dyn_code:
                        raise RuntimeError(f"native trace: dynamic argument {'.'.join(path)} is not a 32-bit scalar")
                    R.add_dyn(i, uo, bri, bai, v[0], self._dyn_code[scalar])

    @staticmethod
    def _static_key(ops) -> list:
        """Everything a trace fixes for the whole block (dynamic leaves and the target compare by role only)."""
        key = []
        for kernel, marker, threads, args_buf, offset, leaves in ops:
            lk = []
            for path, kind, v in leaves:
                if kind in ("buf", "tex"):
                    lk.append((path, kind, id(v)))
                elif kind == "num":
                    lk.append((path, kind, repr(v) if not hasattr(v, "__len__") else repr([v[i] for i in range(len(v))])))
                elif kind == "dyn":
                    lk.append((path, kind, v[0]))
                else:
                    lk.append((path, kind))
            key.append((id(kernel), marker, threads, id(args_buf), offset, tuple(lk)))
        return key

    # ------------------------------------------------------------------ run
    def camera_floats(self, view: int) -> np.ndarray:
        """The 36 floats LiveTrainer's rasterizer would upload for view ``view`` (Rasterizer.upload_camera)."""
        from trainer.backend.render.rasterizer import COS4_SRGB_EXPONENT
        ras, cam = self.t.pipeline.rasterizer, self.t.cams[view]
        data = np.empty(36, dtype=np.float32)
        data[0:16] = cam.view_matrix.flatten()
        data[16:32] = cam.proj_matrix.flatten()
        data[32:34] = ras.width, ras.height
        data[34:36] = COS4_SRGB_EXPONENT * ras.natural_vignetting, 0.0
        return data

    def run_block(self, steps: np.ndarray, views: np.ndarray, lrs: list[AdamLRs], hardness: np.ndarray,
                  sh_degree: int, dens, ctx_cls) -> None:
        """Train global steps ``steps`` (consecutive) on ``views``; one trace, then the native loop."""
        t, p = self.t, self.t.pipeline
        n = len(steps)
        ops = self.trace(int(steps[0]), int(views[0]), lrs[0], float(hardness[0]), sh_degree, dens, ctx_cls)
        self.blocks += 1
        if self.verify and (self.blocks <= 3 or self.blocks % 50 == 0):   # a second trace, every per-step input different: only tagged arguments may change
            j = int(views[-1] if n > 1 and views[-1] != views[0] else (views[0] + 1) % len(t.cams))
            l2 = AdamLRs(**{k: 0.5 * getattr(lrs[0], k) + 1e-3 for k in ("mean", "scale", "rot", "opacity", "color", "sh_rest")})
            other = self.trace(int(steps[0]) + 1, j, l2, float(hardness[0]) * 0.5 + 0.25, sh_degree, dens, ctx_cls)
            a, b = self._static_key(ops), self._static_key(other)
            if a != b:
                bad = [(x[1], [l for l, m in zip(x[5], y[5]) if l != m]) for x, y in zip(a, b) if x != y]
                raise RuntimeError(f"native trace: untagged arguments change between steps: {bad[:4]}")
        self.load(ops)
        uniq, tex_idx = np.unique(np.asarray(views, np.int64), return_inverse=True)
        textures = [t.targets[int(v)] for v in uniq]
        depth_textures = [t.target_depth(int(v)) for v in uniq] if t.depth_channel else []
        cams = np.stack([self.camera_floats(int(v)) for v in views]).astype(np.float32)
        a0 = p.optimizer.step_count
        astep = a0 + 1 + np.arange(n, dtype=np.float64)
        dyn = np.zeros((n, N_SLOTS), np.float64)
        dyn[:, LR_MEAN] = [l.mean for l in lrs]
        dyn[:, LR_SCALE] = [l.scale for l in lrs]
        dyn[:, LR_ROT] = [l.rot for l in lrs]
        dyn[:, LR_OPACITY] = [l.opacity for l in lrs]
        dyn[:, LR_COLOR] = [l.color for l in lrs]
        dyn[:, LR_SH] = [l.sh_rest for l in lrs]
        dyn[:, BC1] = 1.0 - _BETA1 ** astep
        dyn[:, BC2] = 1.0 - _BETA2 ** astep
        dyn[:, ADAM_STEP] = astep
        dyn[:, HARDNESS] = hardness
        dyn[:, PIXEL_PHASE] = p.backward._pixel_phase + np.arange(n)
        # one queue: Python's submits before this block run first, its next ones after it (no wait needed);
        # the runner keeps at most 5 of its own in flight across blocks
        self.runner.run(np.ascontiguousarray(cams), tex_idx.astype(np.int32), textures, depth_textures, np.ascontiguousarray(dyn))
        # host state as if Python had recorded the steps
        p.optimizer.step_count = a0 + n
        p.backward._pixel_phase += n
        p.set_extinction_hardness(float(hardness[-1]))
        p.set_active_sh_degree(sh_degree)
        p.targets.select(t.targets[int(views[-1])], depth=t.target_depth(int(views[-1])))
