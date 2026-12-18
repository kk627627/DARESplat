# Source and license notices

This distribution includes code derived from [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [FastGS](https://github.com/fastgs/FastGS/tree/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f). It retains the [Gaussian Splatting license](LICENSE.md) from Inria and MPII and the [FastGS MIT notice](LICENSE_FASTGS). The Gaussian Splatting terms limit use of the covered software to non-commercial research and evaluation. Retain the applicable notices and licenses when redistributing the code.

DARESplat adapts the training loop, visibility handling, attribute differentiation, scene loading, and evaluation. The source tree includes the following components.

| Component | Origin and license |
| --- | --- |
| Scene, renderer interface, training utilities | 3D Gaussian Splatting and FastGS. See [LICENSE.md](LICENSE.md), [LICENSE_FASTGS](LICENSE_FASTGS), and the source headers. |
| FastGS differentiable rasterizer and simple-knn | Sources shipped with FastGS. [Rasterizer license](submodules/diff-gaussian-rasterization_fastgs/LICENSE.md) and [simple-knn license](submodules/simple-knn/LICENSE.md). |
| GLM headers | G-Truc Creation. [GLM license](submodules/diff-gaussian-rasterization_fastgs/third_party/glm/copying.txt). |
| [Fused SSIM](https://github.com/rahul-goel/fused-ssim) | Rahul Goel. [MIT license](submodules/fused-ssim/LICENSE). |
| [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim) | Evan Su. [MIT license](utils/LICENSE_pytorch_ssim). |
| Spherical harmonics utilities | The PlenOctree Authors. [BSD notice in the source](utils/sh_utils.py). |
| [LPIPS PyTorch](https://github.com/S-aiueo32/lpips-pytorch) | Sou Uchida. [BSD 2-Clause license](lpipsPyTorch/LICENSE). |
| [SkipGS](https://github.com/ASU-ESIC-FAN-Lab/SkipGS/tree/39c0f5b3507e92c47da37eb54eca19eeedbd5349) | Optional controller from version 0.4.0, ESIC-FAN-Lab. [MIT license](third_party/skipgs/LICENSE). |

FastGS also credits [Taming 3DGS](https://github.com/humansensinglab/taming-3dgs), [Speedy-Splat](https://github.com/j-alex-hanson/speedy-splat), and [AbsGS](https://github.com/TY424/AbsGS). Please acknowledge the upstream projects relevant to your work.

No benchmark images, camera reconstructions, pretrained models, or evaluation network weights are bundled. The respective providers' terms apply to any data or weights that you obtain separately.
