# DARESplat

**Dependency-Aware Redundancy Elimination for Efficient 3D Gaussian Splatting Training**

[简体中文](README_zh.md) · [Installation](#installation) · [Quick start](#quick-start) · [Datasets](#datasets) · [Ablations](#ablations) · [Validation](VALIDATION.md)

[**Project page**](https://kk627627.github.io/DARESplat/) · [Compare renders](https://kk627627.github.io/DARESplat/#compare) · [Per-scene results](docs/DARESplat-benchmark.csv)

[![DARESplat novel views of Bicycle and Bonsai](docs/media/preview.gif)](https://kk627627.github.io/DARESplat/)

On one RTX 4090, DARESplat reduced training time on **all 13 scenes** compared with FastGS. The mean per-scene reduction was **12.16%**, with a mean PSNR change of **−0.004 dB**. Both methods retained 30,000 per-view backward passes in these paired seed-0 runs.

Open `docs/index.html` locally to explore five novel-view videos and compare held-out renders for all 13 scenes offline.

DARESplat accelerates scene-specific 3D Gaussian Splatting training on top of [FastGS](https://github.com/fastgs/FastGS). It changes when visibility statistics and Gaussian attribute transformations are computed while preserving the FastGS update schedule.

- **Index-Free Visibility Processing (IVP)** tests projected radii and updates densification statistics in one CUDA kernel. The training loop omits this kernel during refinement. Neither stage builds an explicit list of visible Gaussian indices for the sampled view.
- **Windowed Attribute Differentiation (WAD)** evaluates scale, rotation, and opacity once while the Gaussian parameters remain fixed. Each view backpropagates through the renderer. WAD sums the attribute gradients and applies the shared Jacobian transpose once per completed window.

The default configuration also uses dense fused Adam for the main parameter groups during the first stage. This is an implementation optimization. The optional SkipGS controller is disabled by default.

## Installation

Run all commands from the directory containing `train.py`. The CUDA extension sources and GLM headers are included. A separate FastGS checkout and Git submodule initialization are unnecessary.

The tested system used Ubuntu 22.04 on x86-64, GCC/G++ 11.4, one NVIDIA RTX 4090 (24 GB), and CUDA Toolkit 11.8. Install a compatible NVIDIA driver, the CUDA toolkit with `nvcc`, a C++ compiler, and Conda. The environment pins Python 3.8.20, PyTorch 1.12.1 with the CUDA 11.6 runtime, and torchvision 0.13.1. The Conda runtime alone does not provide the compiler.

```bash
conda env create -f environment.yml
conda activate daresplat
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0

# Tested on RTX 4090 with this PyTorch version
TORCH_CUDA_ARCH_LIST=8.6 bash scripts/install.sh
python -m pip check
```

Adjust `CUDA_HOME` to your toolkit. On another GPU, use `bash scripts/install.sh` for automatic PyTorch architecture selection or specify a supported target. The DARESplat kernels are compiled separately for the active GPU and cached under `~/.cache/daresplat` or `$XDG_CACHE_HOME/daresplat`. Keep `nvcc` available when running training. Rebuild the extensions after changing PyTorch or the CUDA toolkit.

## Quick start

After installation, run this check without downloading a dataset or model weights.

```bash
python scripts/make_toy_scene.py datasets/toy
python train.py -s datasets/toy -m output/toy --smoke
python evaluate.py -m output/toy --skip-lpips --save-images
python -m unittest discover -s tests -v
```

The synthetic scene contains 16 views. The 96-iteration run tests both training stages, saves a PLY, and evaluates two held-out views. Check `output/toy/evaluation/iteration_96/results.json` and the paired images under `renders/` and `gt/`. The short schedule omits topology changes. Use a fresh destination for each generated scene and training run.

## Datasets

Supply an undistorted COLMAP scene. Each image must have a unique filename stem and be directly inside the selected image directory. A Garden example follows.

```text
datasets/garden/
├── images_4/
│   ├── DSC07956.JPG
│   └── ...
└── sparse/0/
    ├── cameras.bin
    ├── images.bin
    └── points3D.bin
```

The loader accepts COLMAP binary or text files and the `PINHOLE` and `SIMPLE_PINHOLE` camera models. It prefers `points3D.ply` if present, with XYZ, RGB, and normal fields. Otherwise it converts the sparse points in the run directory. The source data stay read-only. Views are sorted by filename stem and every eighth view, starting at index zero, is held out. Full training needs at least ten remaining training views.

`--preset auto` selects the scene settings by directory name. Use `--preset garden` for a renamed Garden directory. The presets and optimization parameters are in [config.py](daresplat/config.py).

| Dataset | Scene names | Default image folder |
| --- | --- | --- |
| Mip-NeRF 360 outdoor | bicycle, flowers, garden, stump, treehill | `images_4` |
| Mip-NeRF 360 indoor | bonsai, counter, kitchen, room | `images_2` |
| Tanks and Temples | train, truck | `images` |
| Deep Blending | drjohnson, playroom | `images` |
| Other COLMAP scenes | `generic` | `images` |

Override the folder with `-i`. The factor `-r` downsamples **the selected images** again and defaults to 1. For example, use `-i images -r 4` for full-resolution outdoor photos, or `-i images -r 1` if that folder already contains quarter-resolution images. For comparisons, use the same prepared images in every run.

## Training and evaluation

```bash
python train.py -s datasets/garden -m output/garden --seed 0
python evaluate.py -m output/garden --save-images --fps
```

Training defaults to 30,000 iterations. Use `--data-device cpu` to keep source images in host memory when GPU memory is limited. The renderer and optimizer still require CUDA. Select a GPU with `CUDA_VISIBLE_DEVICES`. Use `python train.py -h` and `python evaluate.py -h` for all options.

| Output relative to `-m` | Contents |
| --- | --- |
| `config.json` | Resolved paths, scene settings, components, seed, and schedule |
| `training.json` | Synchronized training times, GPU memory, camera order digests, and window counts |
| `input.ply` and `cameras.json` | Initial point cloud and camera metadata |
| `point_cloud/iteration_30000/point_cloud.ply` | Final Gaussian model for rendering |
| `evaluation/iteration_30000/results.json` | Mean held-out quality and optional FPS |
| `evaluation/iteration_30000/per_view.json` | Metrics for each test camera |

All variants use the same native FastGS renderer for evaluation. Metrics are computed from 8-bit RGB predictions and references, even when image export is disabled. The default metrics are PSNR (dB), SSIM, and VGG-LPIPS. On first use, PyTorch downloads the VGG16 and LPIPS weights if missing. Use `--skip-lpips` for offline PSNR and SSIM. The `--fps` option measures ten complete test passes after ten warmup passes, excluding scoring and image I/O.

Use `python evaluate.py -m output/garden -s /new/path/garden` if the data move. Repeated evaluations create numbered directories. To choose a new report directory, pass `-o PATH`. The saved model supports evaluation. Resuming optimizer state is outside the scope of this release.

## Ablations

Use `--method` to select one of the eight configurations. The table follows the component ablation order in the paper.

| ID | `--method` | IVP | WAD | Fused Adam |
| --- | --- | :---: | :---: | :---: |
| A | `fastgs` | | | |
| B | `ivp` | ✓ | | |
| C | `wad` | | ✓ | |
| D | `adam` | | | ✓ |
| E | `ivp-wad` | ✓ | ✓ | |
| F | `ivp-adam` | ✓ | | ✓ |
| G | `wad-adam` | | ✓ | ✓ |
| H | `daresplat` (default) | ✓ | ✓ | ✓ |

```bash
# Matched baseline
python train.py -s datasets/garden -m output/garden-fastgs --method fastgs --seed 0
python evaluate.py -m output/garden-fastgs

# Optional SkipGS comparison
for method in fastgs daresplat; do
    python train.py -s datasets/garden -m "output/garden-$method-skip" \
        --method "$method" --seed 0 --skipgs
    python evaluate.py -m "output/garden-$method-skip"
done
```

For timing comparisons, use the same image files, seed, device, memory placement, and SkipGS setting. `training_seconds` excludes loading, initialization, a disposable warmup run, model export, and evaluation. GPU operations are synchronized at each iteration. CUDA floating-point reductions can still vary across runs.

## Implementation guide

| File | Role |
| --- | --- |
| [training.py](daresplat/training.py) | Training loop, density control, optimizer steps, and optional SkipGS |
| [schedule.py](daresplat/schedule.py) | One-based iteration boundaries and ablation settings |
| [ops.cu](daresplat/cuda/ops.cu) and [ops.py](daresplat/ops.py) | IVP, fused Adam, and CUDA loading |
| [wad.py](daresplat/wad.py) | Shared attributes, accumulated gradients, and window invalidation |
| [gaussian_renderer](gaussian_renderer/__init__.py) | FastGS renderer interface and optional visibility indices |
| [tests](tests/) | CUDA reference checks, gradient equivalence, schedule, and end-to-end evaluation |

Statistics are collected through iteration 14,999. Iteration 15,000 still uses the first-stage parameter update. WAD starts at 15,001. Refinement updates use global multiples of 32 through iteration 20,000 and multiples of 64 thereafter. Pruning replaces the Gaussian tensors and discards the pending window, including at the coincident update at 24,000. The final window propagates at 30,000 without an additional optimizer step. See [validation](VALIDATION.md) for the expected counts.

## Acknowledgments and licensing

This implementation builds on [FastGS](https://github.com/fastgs/FastGS) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). The optional backward-skipping controller comes from [SkipGS](https://github.com/ASU-ESIC-FAN-Lab/SkipGS).

The included Gaussian Splatting code is subject to the [Gaussian Splatting license](LICENSE.md), which limits use to non-commercial research and evaluation. See [NOTICE.md](NOTICE.md) for the component licenses and attributions. Datasets and pretrained weights are distributed separately.
