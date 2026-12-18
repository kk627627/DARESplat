"""Train DARESplat or a matched FastGS ablation on a COLMAP scene."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from daresplat.config import PRESETS, configure, load_scene
from daresplat.schedule import METHODS, SMOKE, Schedule


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--source", type=Path, required=True, help="COLMAP scene root")
    parser.add_argument("-m", "--model", type=Path, required=True, help="New output directory")
    parser.add_argument("-i", "--images", help="Image subdirectory (default depends on preset)")
    parser.add_argument(
        "-r",
        "--resolution",
        type=int,
        default=1,
        choices=[1, 2, 4, 8],
        help="Additional downsampling factor for the selected images",
    )
    parser.add_argument(
        "--preset",
        choices=["auto", *PRESETS],
        default="auto",
        help="By default, infer scene settings from the source directory name",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="daresplat",
        help="Training configuration (default: daresplat)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--data-device",
        choices=["cpu", "cuda"],
        default="cuda",
        help="Where to keep source images. Training always uses CUDA.",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run a 96-iteration installation check"
    )
    parser.add_argument("--skipgs", action="store_true", help="Also enable SkipGS in refinement")
    parser.add_argument("--quiet", action="store_true", help="Hide the progress bar")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Use a seed in [0, 2**32).")
    return args


def main():
    args = parse_args()
    try:
        preset, dataset, opt, pipe = configure(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Training requires a visible CUDA GPU and a CUDA-enabled PyTorch build.")
    from daresplat.training import train

    root = Path(dataset.model_path)
    try:
        root.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(
            f"{root} already exists. Choose a new -m path to keep earlier runs intact."
        )
    schedule = SMOKE if args.smoke else Schedule()
    components = METHODS[args.method]
    print(f"Method: {args.method}, preset: {preset}, images: {dataset.images}, seed: {args.seed}")
    scene, model = load_scene(dataset, args.seed)
    stats = train(scene, model, opt, pipe, schedule, components, args.skipgs, args.quiet)
    scene.save(schedule.iterations)
    dataset.active_sh_degree = model.active_sh_degree
    config = dict(
        dataset=asdict(dataset),
        optimization=asdict(opt),
        pipeline=asdict(pipe),
        preset=preset,
        iterations=schedule.iterations,
        schedule=asdict(schedule),
        seed=args.seed,
        method=args.method,
        components=asdict(components),
        skipgs=args.skipgs,
        smoke=args.smoke,
    )
    (root / "training.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {stats['gaussians']:,} Gaussians to {scene.model_file(schedule.iterations)}")
    print(f"Training: {stats['training_seconds']:.2f} s, counts: {stats['counts']}")


if __name__ == "__main__":
    main()
