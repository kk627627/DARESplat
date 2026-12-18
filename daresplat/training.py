"""DARESplat training, with the original FastGS renderer and density control."""

from collections import Counter
import copy
import hashlib
import math
import random
import struct
import time

import numpy as np
import torch
from fused_ssim import fused_ssim
from tqdm import tqdm

from gaussian_renderer import render_fastgs
from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
from utils.loss_utils import l1_loss

from .ops import fused_adam_step, load_kernels, update_statistics
from .schedule import SMOKE
from .wad import AttributeWindow


@torch.no_grad()
def density_control(scene, model, opt, pipe, bg, result, t, ivp):
    """Update view statistics before any topology changes."""
    radii, points = result["radii"], result["viewspace_points"]
    if ivp:
        update_statistics(model, radii, points.grad)
    else:
        visible = result["visibility_filter"]
        model.max_radii2D[visible] = torch.maximum(model.max_radii2D[visible], radii[visible])
        model.add_densification_stats(points, visible)

    if t > opt.densify_from_iter and t % opt.densification_interval == 0:
        cameras = sampling_cameras(scene.getTrainCameras().copy())
        importance, pruning = compute_gaussian_score_fastgs(
            cameras, model, pipe, bg, opt, DENSIFY=True
        )
        model.densify_and_prune_fastgs(
            max_screen_size=20 if t > opt.opacity_reset_interval else None,
            min_opacity=0.005,
            extent=scene.cameras_extent,
            radii=radii,
            args=opt,
            importance_score=importance,
            pruning_score=pruning,
        )
    if t % opt.opacity_reset_interval == 0:
        model.reset_opacity()


@torch.no_grad()
def step(model, t, refinement, fused):
    """Dense fused Adam applies only to the main groups in the first stage."""
    if fused and not refinement:
        fused_adam_step(model.optimizer)
    else:
        model.optimizer.step()
    model.optimizer.zero_grad(set_to_none=True)
    if refinement or t % 16 == 0:
        model.shoptimizer.step()
        model.shoptimizer.zero_grad(set_to_none=True)


def run(scene, model, opt, pipe, schedule, components, skipgs, quiet=False):
    """Execute one continuous training trajectory. Model I/O is outside this timer."""
    bg = torch.zeros(3, device="cuda")
    stack = scene.getTrainCameras().copy()
    controller = None
    if skipgs:
        from third_party.skipgs import SkipController

        controller = SkipController(
            start_iter=schedule.cutoff,
            threshold=0.0,
            ema_decay=0.95,
            warmup=500,
            min_bwd_ratio="auto",
            step_mode="off",
            enabled=True,
        )

    window = None
    windows = []
    counts = Counter(
        backwards=0,
        skipped=0,
        statistics_updates=0,
        refinement_prunes=0,
        refinement_backwards=0,
        cache_builds=0,
        windows_discarded=0,
        attribute_backwards=0,
    )
    camera_order = [hashlib.sha256(), hashlib.sha256()]
    progress = tqdm(range(1, schedule.iterations + 1), desc="Training", disable=quiet)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for t in progress:
        late = schedule.refinement(t)
        model.update_learning_rate(t)
        if t % 1000 == 0:
            model.oneupSHdegree()
        if not stack:
            stack = scene.getTrainCameras().copy()
        camera = stack.pop(random.randint(0, len(stack) - 1))
        camera_order[late].update(struct.pack("<q", camera.uid))

        if components.wad and late and window is None:
            window = AttributeWindow(model)
            window_start, contributing_views = t, 0
            counts["cache_builds"] += 1

        # IVP never constructs a visible-index list for the sampled view.
        result = render_fastgs(
            camera,
            window if window is not None else model,
            pipe,
            bg,
            opt.mult,
            build_indices=not components.ivp,
        )
        prediction = result["render"]
        truth = camera.original_image.cuda()
        loss = (1 - opt.lambda_dssim) * l1_loss(prediction, truth) + opt.lambda_dssim * (
            1 - fused_ssim(prediction[None], truth[None])
        )
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite training loss at iteration {t}")

        skip = late and controller is not None and controller(camera.uid, value, t)
        if skip:
            counts["skipped"] += 1
        else:
            loss.backward()
            counts["backwards"] += 1
            if late:
                counts["refinement_backwards"] += 1
            if window is not None:
                contributing_views += 1

        if schedule.accumulate(t):
            density_control(scene, model, opt, pipe, bg, result, t, components.ivp)
            counts["statistics_updates"] += 1

        # Propagate through the shared transformations BEFORE updating parameters.
        # FastGS pruning replaces all tensors and discards any pending gradients.
        if window is not None:
            reason = schedule.window_end(t)
            if reason:
                if reason == "prune" or not contributing_views:
                    window.discard()
                    counts["windows_discarded"] += 1
                else:
                    window.flush()
                    counts["attribute_backwards"] += 1
                windows.append(
                    dict(start=window_start, end=t, views=contributing_views, reason=reason)
                )
                window = None

        if schedule.prune(t):
            with torch.no_grad():
                cameras = sampling_cameras(scene.getTrainCameras().copy())
                _, pruning = compute_gaussian_score_fastgs(cameras, model, pipe, bg, opt)
                model.final_prune_fastgs(min_opacity=0.1, pruning_score=pruning)
            counts["refinement_prunes"] += 1

        if schedule.update(t):
            step(model, t, late, components.fused_adam)

        # Match the synchronized per-iteration FastGS measurements.
        torch.cuda.synchronize()
        if t == schedule.cutoff:
            split = time.perf_counter()
        if t % 100 == 0:
            progress.set_postfix(loss=f"{value:.5f}", points=len(model.get_xyz))
        del result, prediction, truth, loss

    end = time.perf_counter()
    return dict(
        training_seconds=end - start,
        densification_seconds=split - start,
        refinement_seconds=end - split,
        final_loss=value,
        counts=dict(counts),
        camera_sequence_sha256=[h.hexdigest() for h in camera_order],
        windows=windows,
    )


def train(scene, model, opt, pipe, schedule, components, skipgs, quiet):
    if components.ivp or components.fused_adam:
        load_kernels()
    if schedule != SMOKE:
        if len(scene.getTrainCameras()) < 10:
            raise ValueError("FastGS density control needs at least ten training views.")
        # Warm up both execution paths with a disposable copy. The real model and
        # its optimizer state have not been touched when timing starts.
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            scratch = copy.deepcopy(model)
            scratch.training_setup(opt)
            run(scene, scratch, opt, pipe, SMOKE, components, skipgs, quiet=True)
            del scratch
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.cuda.empty_cache()

    model.training_setup(opt)
    torch.cuda.reset_peak_memory_stats()
    stats = run(scene, model, opt, pipe, schedule, components, skipgs, quiet)
    stats.update(
        gaussians=len(model.get_xyz),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        train_views=len(scene.getTrainCameras()),
        test_views=len(scene.getTestCameras()),
        gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
    )
    return stats
