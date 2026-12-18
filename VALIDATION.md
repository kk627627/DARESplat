# Release validation

These checks exercise installation, training, export, and evaluation. The scene results below are individual verification runs. Use matched repetitions for performance claims.

## Environment and automated tests

A fresh Conda environment was created from [environment.yml](environment.yml) on Ubuntu 22.04 x86-64. The build used cached Conda packages, Python 3.8.20, PyTorch 1.12.1 (CUDA 11.6), GCC/G++ 11.4, CUDA Toolkit 11.8, and an RTX 4090 with 24 GB of memory. All three native extensions and the DARESplat CUDA kernels were compiled from the included source. `python -m pip check` passed.

The [quick start](README.md#quick-start) was run in a standalone copy. All eight methods completed the 96-step schedule. The default method saved and reloaded a model with 2,869 Gaussians and evaluated two held-out cameras without downloading weights.

```bash
python -m unittest discover -s tests -v
```

All 14 tests passed on the test GPU. They cover IVP against indexed updates, dense Adam against PyTorch, WAD against independent per-view differentiation, window invalidation, iteration boundaries, constant score maps, and a complete offline training and evaluation run with a relocated dataset.

## Full training checks

Each run used seed 0 and 30,000 iterations. All three models were exported, reloaded, and scored with the same native renderer. The LPIPS weights were already in the PyTorch cache.

| Scene | Configuration | Test views | PSNR (dB) | SSIM | VGG-LPIPS |
| --- | --- | ---: | ---: | ---: | ---: |
| Mip-NeRF 360 Garden | `--method fastgs` | 24 | 27.1411 | 0.8423 | 0.1603 |
| Mip-NeRF 360 Garden | `--method daresplat` | 24 | 27.1514 | 0.8422 | 0.1602 |
| Tanks and Temples Train | `--method daresplat --skipgs` | 38 | 22.2006 | 0.8003 | 0.2456 |

Garden used `images_4` and Train used `images`. The Garden runs had matching camera order digests in both stages. The Train run executed 24,580 renderer backward passes and skipped 5,420. These quality metrics and the SkipGS decisions may vary with numerical precision and inputs.

## Default schedule checks

For a complete DARESplat run without SkipGS, inspect the `counts` and `windows` fields of `training.json`.

| Counter | Observed on Garden |
| --- | ---: |
| `backwards` | 30,000 |
| `statistics_updates` | 14,999 |
| `refinement_backwards` | 15,000 |
| `cache_builds` | 317 |
| `windows_discarded` | 4 |
| `attribute_backwards` | 313 |

Pruning closes windows at 18,000, 21,000, 24,000, and 27,000. The event at 24,000 coincides with a scheduled update. WAD therefore propagates 312 times before updates and once at the final iteration, for 313 propagations in total.

Only the configurations listed above were tested for all 30,000 iterations in this release check. Other GPUs, operating systems, toolchains, and benchmark scenes remain unverified.
