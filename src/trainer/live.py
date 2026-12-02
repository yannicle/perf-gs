# Fork addition: incremental ("live") use of the PERF-GS pipeline.
"""LiveTrainer: train a splat while views and splats arrive over time.

The upstream trainer loads a fixed COLMAP scene, trains for a fixed number of steps and exits. This wraps the same
GPU pipeline (rasteriser, loss, backward, Adam, densification) behind an API where
  * views (image + pose) are added at any time,
  * new splats are appended into the free tail of the splat buffers (optimizer state of the new slots zeroed),
  * ``step`` trains on a random one of the views so far, densifying on a rolling schedule,
  * the splat can be rendered (RGB + alpha), read back, or exported at any time.
Everything runs on the thread that created it (the GPU queue is not thread-safe).
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import slangpy as spy

from trainer.backend.densify.morton import morton_bounds  # noqa: F401  (re-exported for callers)
from trainer.backend.export import save_ply
from trainer.backend.memory.primitive_io import gaussian_records
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.common.sh import sh_rest_coeffs
from trainer.config.config import (
    DensificationProperties, IterationContextualVariables, IterationEvents,
)
from trainer.config.resolve import RunConfig, shader_specialization
from trainer.data.colmap import _projection_matrix
from trainer.data.dataset import Camera
from trainer.frontend.cli import parse_args
from trainer.frontend.densification import DensificationController
from trainer.frontend.factory import SlangSessions, create_gpu_queue_lock, create_training_device
from trainer.frontend.queue_limiter import QueueLimiter
from trainer.frontend.schedule import ExtinctionHardnessSchedule, LearningRateSchedule

_SH_C0 = 0.28209479177387814


class LiveTrainer:
    def __init__(self, width: int, height: int, fx: float, fy: float, cx: float, cy: float, *,
                 extent: float = 3.0, max_splats: int = 1_500_000, preset: str = "balanced",
                 sh_degree: int | None = None, world_radius: float = 64.0, densify_every: int = 100,
                 densify_from: int = 300, lr_steps: int = 30_000, max_views: int = 4096, sh_band_steps: int = 750,
                 extra_args: tuple[str, ...] = ()) -> None:
        argv = ["--scene", "-", "--preset", preset, "--downsample", "1", "--no-viewer", "--max-splats", str(max_splats),
                "--densify-mode", "simple", "--densify-every", str(densify_every), "--densify-from", str(densify_from),
                "--densify-to", str(10 ** 9), "--iters", str(lr_steps), "--position-lr-max-steps", str(lr_steps),
                "--image-residency", "gpu", "--eval", "0", *extra_args]
        if sh_degree is not None:
            argv += ["--sh-degree", str(sh_degree)]
        self.args = args = parse_args(argv)
        self.width, self.height, self.extent = width, height, extent
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.config = RunConfig.from_args(args, extent)
        self.device = create_training_device(args)
        sessions = SlangSessions(self.device)
        self.pipeline = TrainingPipeline(
            self.device, width, height, max_splats=max_splats, gpu_lock=create_gpu_queue_lock(viewer_enabled=False),
            raster_config=self.config.raster, loss_config=replace(self.config.loss, mask_thresh=0.5), regularization_config=self.config.regularization,
            appearance_config=self.config.appearance, stbn_config=self.config.stbn, densify_mode=self.config.densify_mode,
            slang_session=sessions.session_for(shader_specialization(args)))
        p = self.pipeline
        self.max_splats = max_splats
        self.lr = LearningRateSchedule(self.config.base_lrs, extent, self.config.position_lr_max_steps,
                                       lr_steps, self.config.scale_rotation_lr_decay)
        self.hardness = ExtinctionHardnessSchedule(args.extinction_hardness, args.extinction_hardness_warmup)
        self.limiter = QueueLimiter(p.runtime)
        r = float(world_radius)
        self.densifier = DensificationController(
            pipeline=p, args=args, densify_mode=self.config.densify_mode, densify_cfg=self.config.densify,
            structure_cfg=self.config.structure, extent=extent, image_width=width, image_height=height,
            morton_world_min=np.array([-r] * 3, np.float32), morton_world_max=np.array([r] * 3, np.float32),
            extinction_hardness_schedule=self.hardness, queue_limiter=self.limiter)
        self.kern = p.kernels.load({
            "clear_range": ("optimizers/grad_utils.slang", "clearUintRange"),
            "clear_adam": ("optimizers/grad_utils.slang", "clearAdamRange"),
            "copy_floats": ("optimizers/grad_utils.slang", "copyFloatRange")})
        self.cams: list[Camera] = []
        self.targets: list[spy.Texture] = []
        self.enabled: list[bool] = []
        self.kind: list[int] = []         # caller-defined class of each view (e.g. which rig view), for sampling weights
        self.viewers: dict[tuple[int, int], tuple] = {}   # (w, h) -> (viewer-only pipeline, step it last synced at)
        self.step_count = 0          # training steps so far
        self.densify_every, self.densify_from = densify_every, densify_from
        self.sh_band = sh_band_steps          # live: a new SH band every N steps (the CLI scales it with the run length)
        self.rng = np.random.default_rng(0)
        self.timing = {"train": 0.0, "append": 0.0, "densify": 0.0}
        p.rasterizer.natural_vignetting = 0.0
        self._mip_views = 0
        self.n = 0                   # splat count as known on the host (updated after densify)
        self.live_lr_frac = 0.25     # position lr held at the schedule's value this far along while live

    # ------------------------------------------------------------------ views
    def camera(self, w2c: np.ndarray) -> Camera:
        proj = _projection_matrix(self.fx, self.fy, self.cx, self.cy, self.width, self.height)
        return Camera(view_matrix=np.ascontiguousarray(w2c, np.float32), proj_matrix=proj, image_size=(self.width, self.height))

    def add_view(self, image: np.ndarray, w2c: np.ndarray, mask: np.ndarray | None = None, kind: int = 0) -> int:
        """``image``: (H, W, 3) uint8 or float [0,1] sRGB RGB; ``w2c``: 4x4 world->camera (OpenCV axes);
        ``mask``: optional (H, W) bool, False = pixel excluded from training (robot, people)."""
        if image.dtype != np.uint8:
            image = np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)
        alpha = np.full(image.shape[:2] + (1,), 255, np.uint8) if mask is None else (mask[..., None].astype(np.uint8) * 255)
        tex = self.pipeline.targets.create(np.concatenate([image, alpha], -1))
        self.targets.append(tex); self.cams.append(self.camera(w2c)); self.enabled.append(True); self.kind.append(kind)
        return len(self.cams) - 1

    def set_pose(self, view_id: int, w2c: np.ndarray) -> None:
        self.cams[view_id] = self.camera(w2c)

    def set_enabled(self, view_id: int, on: bool) -> None:
        self.enabled[view_id] = on

    def update_mip_cameras(self, max_cams: int = 64, compute: bool = True) -> None:
        """Mip-Splatting's 3D filter depends on the training cameras: refresh from a subsample of the views so far."""
        if not self.pipeline.raster_config.mip_enabled or not self.cams:
            return
        ids = np.linspace(0, len(self.cams) - 1, min(max_cams, len(self.cams))).astype(int)
        self.pipeline.mip_filter.set_cameras([self.cams[i] for i in ids])
        self._mip_views = len(self.cams)
        if compute:
            self.pipeline.mip_filter.compute()

    # ------------------------------------------------------------------ splats
    def count(self) -> int:
        self.pipeline.runtime.wait_for_idle()
        self.n = self.pipeline.primitives.count()
        return self.n

    def append(self, means: np.ndarray, rgb: np.ndarray, scales: np.ndarray, opacity: float = 0.1,
               quats: np.ndarray | None = None) -> int:
        """Add splats: ``means`` (k,3) world, ``rgb`` (k,3) sRGB 0..1, ``scales`` (k,) or (k,3) linear (std dev, world units)."""
        t0 = time.time(); p = self.pipeline; k = len(means)
        if k == 0:
            return 0
        n = self.count()
        k = min(k, self.max_splats - n)
        if k <= 0:
            return 0
        means, rgb = means[:k], rgb[:k]
        sc = np.broadcast_to(np.asarray(scales, np.float32).reshape(len(scales), -1)[:k], (k, 3))
        if quats is None:
            quats = np.zeros((k, 4), np.float32); quats[:, 0] = 1.0
        rec = gaussian_records(p.primitives.dtype, means=np.asarray(means, np.float32), log_scales=np.log(np.maximum(sc, 1e-6)).astype(np.float32),
                               rot_quats=np.asarray(quats[:k], np.float32), opacities=np.full(k, opacity, np.float32),
                               color_logits=((np.asarray(rgb, np.float32) - 0.5) / _SH_C0).astype(np.float32))
        floats = rec.view(np.float32).reshape(-1)
        stage = self.device.create_buffer(size=floats.nbytes, usage=spy.BufferUsage.shader_resource, data=floats)
        rec_f = p.primitives.dtype.itemsize // 4
        b = p.buffers
        with p.commands.recording("append_splats"):
            p.commands.dispatch(self.kern.copy_floats, "append_copy", thread_count=[floats.size, 1, 1], src=stage,
                                dst=b.primitive.values.storage, dst_offset=n * rec_f, count=floats.size)
            p.commands.dispatch(self.kern.clear_adam, "append_clear_adam", thread_count=[k, 1, 1],
                                adam_state=b.adam.state.storage, begin=n, count=k)
            if b.sh_enabled:
                fu = b.sh.feat_uints
                p.commands.dispatch(self.kern.clear_range, "append_clear_rest", thread_count=[k * fu, 1, 1],
                                    buffer=b.sh.features_rest.storage, begin=n * fu, count=k * fu, plane_stride=0, planes=1)
                planes = b.sh.moment_planes
                p.commands.dispatch(self.kern.clear_range, "append_clear_rest_moments", thread_count=[k * planes, 1, 1],
                                    buffer=b.sh.adam_rest.storage, begin=n, count=k, plane_stride=self.max_splats, planes=planes)
        p.runtime.wait_for_idle()
        p.primitives.set_count(n + k)
        self.n = n + k
        p.densify_stats.clear()
        self.timing["append"] += time.time() - t0
        return k

    def kill(self, ids: np.ndarray) -> None:
        """Make splats transparent so the next densify tick prunes them."""
        self.sync(); p = self.pipeline; rec = p.primitives.read()
        rec["opacity"][np.asarray(ids)] = -20.0
        p.primitives.write(rec)

    # ------------------------------------------------------------------ training
    def _lrs(self, step: int, final: tuple[int, int] | None):
        t = min(step, int(self.config.position_lr_max_steps * self.live_lr_frac))
        if final is not None:                      # (step the final phase began, its length)
            f = min(max((step - final[0]) / max(final[1], 1), 0.0), 1.0)
            t = int(self.config.position_lr_max_steps * (self.live_lr_frac + (1 - self.live_lr_frac) * f))
        return self.lr.at(t)

    def step(self, n: int = 1, *, kind_weights: np.ndarray | None = None, recent_frac: float = 0.0, recent_n: int = 40,
             final: tuple[int, int] | None = None) -> None:
        """Train ``n`` steps on random enabled views. ``kind_weights[k]``: relative weight of views added with kind k;
        ``recent_frac`` of the steps draw from the ``recent_n`` newest views."""
        ids = np.flatnonzero(self.enabled)
        if len(ids) == 0 or self.n == 0:
            return
        w = np.ones(len(ids)) if kind_weights is None else np.asarray(kind_weights, float)[np.asarray(self.kind)[ids]]
        pr = w / w.sum(); rid = ids[-recent_n:]; rw = w[-recent_n:]; rp = rw / rw.sum()
        p, t0 = self.pipeline, time.time()
        for _ in range(n):
            self.step_count += 1; s = self.step_count
            v = int(self.rng.choice(rid, p=rp)) if recent_frac and self.rng.random() < recent_frac else int(self.rng.choice(ids, p=pr))
            p.targets.select(self.targets[v])
            ctx = IterationContextualVariables(
                hardness_value=self.hardness.at(s), sh_degree=min(self.config.appearance.sh_degree, s // self.sh_band),
                densification_variables=DensificationProperties(track_blend_weight=False, track_screen_grad=True))
            self.limiter.before_submit()
            p.train_step(self.cams[v], lrs=self._lrs(s, final), contextual=ctx)
            self.limiter.record(p.last_submit_id)
            growing = final is None or (s - final[0]) <= 0.63 * final[1]       # CLI: densify until 63% of the run, lr decays over all of it
            if not growing and p.raster_config.mip_enabled and s % 100 == 0:
                p.mip_filter.compute()                                          # as the CLI after its last densify tick
            if growing and s >= self.densify_from and s % self.densify_every == 0:
                t1 = time.time()
                ev = IterationEvents(iteration=s, densify=True, opacity_reset=False, structure=False, preview=False, render_all=False,
                                     log=False, eval=False, psnr_curve=False, morton=False, mip_after_densify=p.raster_config.mip_enabled,
                                     mip_periodic=False, blend_prune=False)
                if self._mip_views == 0 or len(self.cams) >= 1.25 * self._mip_views:
                    self.update_mip_cameras(compute=False)
                if self.n < self.max_splats:
                    out = self.densifier.run(s, ev, self.n); self.n = out.count
                self.timing["densify"] += time.time() - t1
        self.timing["train"] += time.time() - t0 - 0.0

    def invalidate_viewers(self) -> None:
        for v in self.viewers.values():
            v[1] = -10 ** 9

    def sync(self) -> None:
        self.pipeline.runtime.wait_for_idle()

    # ------------------------------------------------------------------ output
    def render(self, w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """RGB (H,W,3) float and alpha (H,W) of the current splat from ``w2c``, at the training resolution."""
        p = self.pipeline
        p.set_active_sh_degree(min(self.config.appearance.sh_degree, self.step_count // self.sh_band))
        p.render(self.camera(w2c))
        img = p.read_output_image()
        return img[..., :3], (img[..., 3] if img.shape[-1] > 3 else np.ones(img.shape[:2], np.float32))

    def state(self, bake: bool = False) -> dict:
        """Splat arrays. The trainer renders with Mip-Splatting's 3D filter (scale^2 += f^2, opacity *= coef3d); with ``bake`` the
        returned scales / opacities include it, so a renderer without the filter (gsplat, Unreal, ...) shows what the trainer sees."""
        self.sync(); p = self.pipeline
        if bake and p.raster_config.mip_enabled and self.cams:
            self.update_mip_cameras(); self.sync()
        rec = p.primitives.read()
        out = dict(means=rec["mean"].copy(), scales=np.exp(rec["log_scale"]), log_scales=rec["log_scale"].copy(), quats=rec["rot_quat"].copy(),
                   opacities=1 / (1 + np.exp(-rec["opacity"])), opacity_logits=rec["opacity"].copy(), sh0=rec["sh0"].copy())
        if p.buffers.sh_enabled:
            out["rest"] = p.primitives.read_features_rest(len(rec))
        if bake and p.raster_config.mip_enabled:
            f = p.buffers.primitive.filter_3d.to_numpy().view(np.float32)[:len(rec)].astype(np.float64)
            s2 = np.exp(2 * rec["log_scale"].astype(np.float64)); s2f = s2 + (f ** 2)[:, None]
            coef = np.sqrt(np.prod(s2, 1) / np.prod(s2f, 1))
            pr = np.clip(out["opacities"] * coef, 1e-6, 1 - 1e-6)
            out["log_scales"] = (0.5 * np.log(s2f)).astype(np.float32); out["scales"] = np.exp(out["log_scales"])
            out["opacities"] = pr.astype(np.float32); out["opacity_logits"] = np.log(pr / (1 - pr)).astype(np.float32)
        return out

    def means(self) -> np.ndarray:
        self.sync(); return self.pipeline.primitives.read()["mean"].copy()

    # ---- rendering at other resolutions (preview window, held-out evaluation): a viewer-only pipeline per size, refreshed from the trainer
    def _viewer(self, w: int, h: int) -> TrainingPipeline:
        key = (w, h); p = self.pipeline
        cap = min(self.max_splats, int(max(self.n, 50_000) * 1.3))          # sized to the splat so far, not to the trainer's capacity
        if key not in self.viewers:
            self.viewers[key] = [TrainingPipeline(self.device, w, h, max_splats=cap, raster_config=p.raster_config,
                                                  appearance_config=p.appearance_config, viewer_only=True,
                                                  slang_session=p.slang_session), -10 ** 9]
        return self.viewers[key][0]

    def _sync_viewer(self, key: tuple[int, int], every: int) -> None:
        v = self.viewers[key]
        if self.step_count - v[1] < every and v[1] >= 0:
            return
        p = self.pipeline; self.sync(); rec = p.primitives.read(); n = len(rec)
        if n > v[0].max_splats:                                              # the splat outgrew this viewer: reallocate (contents are reloaded below)
            v[0].resize(min(self.max_splats, int(n * 1.3)))
        rest = p.primitives.read_features_rest(n) if p.buffers.sh_enabled else None
        f3d = p.buffers.primitive.filter_3d.to_numpy().view(np.float32)[:n] if p.raster_config.mip_enabled else None
        v[0].load_snapshot(rec["mean"], rec["log_scale"], rec["rot_quat"], np.zeros(n, np.float32), rec["sh0"], features_rest=rest,
                           filter_3d=f3d, mip_kernel_size=p.raster_config.kernel_size,
                           active_sh_degree=min(self.config.appearance.sh_degree, self.step_count // self.sh_band),
                           opacity_logits=rec["opacity"], reset_optimizer=False)
        v[1] = self.step_count

    def render_at(self, w2c: np.ndarray, fx: float, fy: float, cx: float, cy: float, w: int, h: int, *, sync_every: int = 300):
        """RGB (h,w,3) and alpha (h,w) from any intrinsics / size. Non-training sizes use a copy of the splat refreshed every ``sync_every`` steps."""
        if (w, h) == (self.width, self.height) and np.allclose([fx, fy, cx, cy], [self.fx, self.fy, self.cx, self.cy], atol=1e-3):
            return self.render(w2c)
        pipe = self._viewer(w, h); self._sync_viewer((w, h), sync_every)
        cam = Camera(view_matrix=np.ascontiguousarray(w2c, np.float32), proj_matrix=_projection_matrix(fx, fy, cx, cy, w, h), image_size=(w, h))
        pipe.render(cam); img = pipe.read_output_image()
        return img[..., :3], (img[..., 3] if img.shape[-1] > 3 else np.ones(img.shape[:2], np.float32))

    def save(self, path: str) -> None:
        self.sync(); save_ply(self.pipeline, path)
