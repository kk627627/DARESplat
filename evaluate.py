"""Evaluate a saved DARESplat or FastGS model on held-out views."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-m", "--model", type=Path, required=True, help="Directory produced by train.py"
    )
    parser.add_argument(
        "-s", "--source", type=Path, help="Override the saved dataset directory if it has moved"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="New report directory (default: MODEL/evaluation/iteration_N)",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save paired test renders and reference images as RGB PNGs",
    )
    parser.add_argument(
        "--skip-lpips",
        action="store_true",
        help="Compute PSNR and SSIM only, without downloading network weights",
    )
    parser.add_argument(
        "--fps",
        action="store_true",
        help="Time the native renderer over 10 test passes after 10 warmups",
    )
    return parser.parse_args()


def report_directory(model_dir, iteration, output):
    """Reserve a fresh directory, even when two evaluations start together."""
    if output is not None:
        output = output.expanduser()
        try:
            output.mkdir(parents=True)
        except FileExistsError:
            raise SystemExit("Report directory already exists. Choose a new --output path.")
        return output
    base = model_dir / "evaluation" / f"iteration_{iteration}"
    path = base
    suffix = 1
    while True:
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            suffix += 1
            path = base.with_name(f"{base.name}_{suffix}")


def png_rgb(image, device=None):
    """Match the RGB values obtained by saving and reopening an 8-bit PNG."""
    from PIL import Image
    import torch
    from torchvision.transforms.functional import to_tensor

    pixels = (
        image[:3].mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
    )
    pil = Image.fromarray(pixels)
    return to_tensor(pil).unsqueeze(0).to(device or image.device), pil


def benchmark(views, render):
    """Measure complete passes, excluding loading, image conversion and scoring."""
    import torch

    for _ in range(10):
        for view in views:
            render(view)
    elapsed = []
    for _ in range(10):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for view in views:
            render(view)
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
    return len(views) * len(elapsed) / sum(elapsed)


def evaluate(args):
    import torch
    from tqdm import tqdm

    if not torch.cuda.is_available():
        raise SystemExit("Evaluation requires a CUDA-capable GPU and CUDA-enabled PyTorch.")

    from daresplat.config import load_run, load_scene
    from gaussian_renderer import render_fastgs
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    root = args.model.expanduser().resolve()
    dataset, opt, pipe, iteration = load_run(root, args.source)
    scene, gaussians = load_scene(dataset, seed=0, iteration=iteration)
    views = sorted(scene.getTestCameras(), key=lambda view: view.image_name)
    if not views:
        raise SystemExit("No held-out views. Use a scene with a test split for evaluation.")
    if len({v.image_name for v in views}) != len(views):
        raise SystemExit("Test camera names must be unique.")

    background = torch.full((3,), float(dataset.white_background), device="cuda")

    def render(camera):
        return render_fastgs(camera, gaussians, pipe, background, opt.mult)["render"]

    criterion = None
    if not args.skip_lpips:
        from lpipsPyTorch.modules.lpips import LPIPS

        try:
            criterion = LPIPS("vgg").cuda().eval()
        except OSError as exc:
            raise SystemExit(
                f"Could not load VGG/LPIPS weights ({exc}). "
                "Use --skip-lpips for offline PSNR and SSIM."
            ) from exc

    out = report_directory(root, iteration, args.output)
    print(f"Writing evaluation to {out}")
    if args.save_images:
        (out / "renders").mkdir()
        (out / "gt").mkdir()
    per_view = {}
    with torch.no_grad():
        for idx, view in enumerate(tqdm(views, desc="Test views")):
            prediction, rendered = png_rgb(render(view))
            target, reference = png_rgb(view.original_image, prediction.device)
            metrics = {
                "PSNR": psnr(prediction, target).mean().item(),
                "SSIM": ssim(prediction, target).mean().item(),
            }
            if criterion is not None:
                metrics["LPIPS"] = criterion(prediction, target).mean().item()
            if not all(math.isfinite(x) for x in metrics.values()):
                raise ValueError(f"Non-finite test metric for {view.image_name}: {metrics}")
            per_view[view.image_name] = metrics
            if args.save_images:
                filename = f"{idx:05d}.png"
                rendered.save(out / "renders" / filename)
                reference.save(out / "gt" / filename)

    del criterion, prediction, target
    torch.cuda.empty_cache()
    summary = {
        "iteration": iteration,
        "test_views": len(views),
        "gaussians": len(gaussians.get_xyz),
    }
    for key in next(iter(per_view.values())):
        summary[key] = statistics.mean(row[key] for row in per_view.values())
    # Dictionary order matches the numbered PNG pairs.
    (out / "per_view.json").write_text(json.dumps(per_view, indent=2) + "\n")
    if args.fps:
        with torch.no_grad():
            summary["FPS"] = benchmark(views, render)
    report = json.dumps(summary, indent=2)
    (out / "results.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    evaluate(parse_args())
