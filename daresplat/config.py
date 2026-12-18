"""Portable configuration and the FastGS scene presets used for DARESplat."""

from dataclasses import dataclass
import json
from pathlib import Path
import random

# Only values that differ from the common settings are listed.
PRESETS = {
    "generic": {},
    "bicycle": {},
    "flowers": dict(dense=0.005, grad_abs_thresh=0.0015),
    "garden": dict(highfeature_lr=0.02, loss_thresh=0.06, grad_abs_thresh=0.0008),
    "stump": dict(dense=0.004, grad_abs_thresh=0.0015),
    "treehill": dict(dense=0.01, grad_abs_thresh=0.002),
    "room": dict(highfeature_lr=0.02, grad_abs_thresh=0.0008),
    "counter": dict(highfeature_lr=0.02, grad_abs_thresh=0.0008),
    "kitchen": dict(highfeature_lr=0.02, grad_abs_thresh=0.0006),
    "bonsai": dict(highfeature_lr=0.02, grad_abs_thresh=0.0006),
    "truck": dict(highfeature_lr=0.04, grad_abs_thresh=0.0009, mult=0.7),
    "train": dict(highfeature_lr=0.042, grad_abs_thresh=0.0015, dense=0.01, mult=0.7),
    "playroom": dict(highfeature_lr=0.0015, dense=0.003, mult=0.7),
    "drjohnson": dict(highfeature_lr=0.0025, dense=0.013, mult=0.7),
}
OUTDOOR = {"bicycle", "flowers", "garden", "stump", "treehill"}
INDOOR = {"room", "counter", "kitchen", "bonsai"}


@dataclass
class Dataset:
    source_path: str
    model_path: str
    images: str
    resolution: int = 1
    data_device: str = "cuda"
    sh_degree: int = 3
    white_background: bool = False
    active_sh_degree: int = 0


@dataclass
class Optimization:
    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    position_lr_delay_mult: float = 0.01
    position_lr_max_steps: int = 30000
    opacity_lr: float = 0.025
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    lowfeature_lr: float = 0.0025
    highfeature_lr: float = 0.005
    percent_dense: float = 0.001
    lambda_dssim: float = 0.2
    loss_thresh: float = 0.1
    grad_abs_thresh: float = 0.0012
    grad_thresh: float = 0.0002
    dense: float = 0.001
    mult: float = 0.5
    densification_interval: int = 500
    densify_from_iter: int = 500
    opacity_reset_interval: int = 3000


@dataclass
class Pipeline:
    convert_SHs_python: bool = False
    compute_cov3D_python: bool = False
    debug: bool = False


def configure(args):
    source = args.source.expanduser().absolute()
    preset = args.preset
    if preset == "auto":
        preset = source.name.lower()
        if preset not in PRESETS:
            preset = "generic"
    images = args.images
    if images is None:
        images = "images_4" if preset in OUTDOOR else "images_2" if preset in INDOOR else "images"
    if not (source / "sparse" / "0").is_dir():
        raise ValueError(f"Expected a COLMAP reconstruction at {source / 'sparse/0'}")
    if not (source / images).is_dir():
        raise ValueError(f"Missing {source / images}. Use -i to specify the image folder.")
    dataset = Dataset(
        str(source),
        str(args.model.expanduser().resolve()),
        images,
        args.resolution,
        args.data_device,
    )
    return preset, dataset, Optimization(**PRESETS[preset]), Pipeline()


def load_scene(dataset, seed, iteration=None):
    import numpy as np
    import torch
    from scene import GaussianModel, Scene

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, model, load_iteration=iteration, shuffle=iteration is None)
    scene.getTestCameras().sort(key=lambda cam: cam.image_name)
    if iteration is not None:
        model.active_sh_degree = dataset.active_sh_degree
    return scene, model


def load_run(model, source=None):
    """Read plain JSON, allowing a saved experiment and its data to move."""
    path = Path(model).resolve()
    config = path / "config.json"
    if not config.is_file():
        raise SystemExit(f"Missing {config}. Supply a completed train.py output directory.")
    data = json.loads(config.read_text())
    dataset = Dataset(**data["dataset"])
    dataset.model_path = str(path)
    if source is not None:
        dataset.source_path = str(Path(source).expanduser().resolve())
    return (
        dataset,
        Optimization(**data["optimization"]),
        Pipeline(**data["pipeline"]),
        int(data["iterations"]),
    )
