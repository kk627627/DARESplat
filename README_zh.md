# DARESplat

**Dependency-Aware Redundancy Elimination for Efficient 3D Gaussian Splatting Training**

[English](README.md) · [验证记录](VALIDATION.md) · [第三方代码与许可](NOTICE.md)

[**项目主页**](https://kk627627.github.io/DARESplat/?lang=zh) · [渲染对比](https://kk627627.github.io/DARESplat/?lang=zh#compare) · [逐场景结果](docs/DARESplat-benchmark.csv)

[![DARESplat 在 Bicycle 和 Bonsai 场景的新视角渲染](docs/media/preview.gif)](https://kk627627.github.io/DARESplat/?lang=zh)

在单张 RTX 4090 上，DARESplat 相比 FastGS 在 13 个场景上均缩短了训练时间，逐场景平均节时 **12.16%**，平均 PSNR 变化为 **−0.004 dB**。两种方法均保留 30,000 次逐视角反向传播。以上为随机种子 0 的配对实验结果。

也可以下载仓库后直接打开 `docs/index.html`，离线浏览五段新视角视频和 13 组同视角渲染对比。

DARESplat 在 FastGS 的参数更新调度下，减少 3D Gaussian Splatting 训练中重复执行的计算。核心方法包括两个模块。

- **Index-Free Visibility Processing（IVP）** 根据投影半径判断可见性，在一个 CUDA 内核中原位更新致密化统计量。进入细化阶段后跳过统计内核。两个阶段都无需为当前采样视角构造显式可见高斯索引列表。
- **Windowed Attribute Differentiation（WAD）** 在参数固定的窗口内只计算一次尺度、旋转和不透明度。各视角分别完成渲染器反向传播，累积属性梯度后再统一通过属性变换反向传播。

默认配置还在第一阶段对主要参数组使用融合 Adam。这是一项工程优化。可选的 SkipGS 默认关闭。

## 1. 安装

在包含 `train.py` 的目录中执行以下命令。仓库已包含三个 CUDA 扩展的源码和 GLM 头文件，可直接解压使用，无需另行克隆 FastGS 或初始化 Git 子模块。

验证环境为 Ubuntu 22.04、GCC/G++ 11.4、单张 NVIDIA RTX 4090 24 GB 和 CUDA Toolkit 11.8。请预先安装 NVIDIA 驱动、带 `nvcc` 的 CUDA Toolkit、C++ 编译器和 Conda。`environment.yml` 固定了 Python 3.8.20、PyTorch 1.12.1、CUDA 11.6 运行时及 torchvision 0.13.1。Conda 中的运行时不含编译所需的 `nvcc`。

```bash
conda env create -f environment.yml
conda activate daresplat
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0

# 在 RTX 4090 和上述 PyTorch 版本上验证过的编译参数
TORCH_CUDA_ARCH_LIST=8.6 bash scripts/install.sh
python -m pip check
```

根据本机实际位置设置 `CUDA_HOME`。其他 GPU 可先用 `bash scripts/install.sh` 自动选择 PyTorch 扩展的编译架构。DARESplat 的 CUDA 内核会按当前 GPU 架构单独编译，默认缓存在 `~/.cache/daresplat` 下。训练时也需要能找到 `nvcc`。更换 PyTorch 或 CUDA Toolkit 后请重新编译。

## 2. 快速验证

安装后可离线生成一个包含 16 个视角的 COLMAP 小场景，完成训练、PLY 导出、重新加载和测试视角渲染。

```bash
python scripts/make_toy_scene.py datasets/toy
python train.py -s datasets/toy -m output/toy --smoke
python evaluate.py -m output/toy --skip-lpips --save-images
python -m unittest discover -s tests -v
```

短训练共 96 步，覆盖两个训练阶段，省略高斯增删。查看 `output/toy/evaluation/iteration_96/results.json` 中两个测试视角的平均指标，以及 `renders/` 和 `gt/` 内的对应图像。生成场景和训练时都需指定新目录，以保留已有结果。

## 3. 准备真实场景

以 Garden 为例，目录结构如下。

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

支持 COLMAP 二进制和文本格式，使用去畸变的 `PINHOLE` 或 `SIMPLE_PINHOLE` 相机。图像需平铺在指定目录中，去掉扩展名后的文件名须唯一。若存在 `points3D.ply`，加载器会优先读取其中的坐标、RGB 和法向量。否则会在训练输出目录中转换初始点云，原始数据目录可设为只读。

图像按文件主名排序，从索引 0 开始每 8 张取 1 张作为测试视角。完整训练需保留至少 10 张训练图像。程序根据场景目录名自动选择 [场景参数](daresplat/config.py)，若目录改名可用 `--preset garden` 等参数指定。

| 数据集 | 场景目录名 | 默认图像目录 |
| --- | --- | --- |
| Mip-NeRF 360 室外 | bicycle、flowers、garden、stump、treehill | `images_4` |
| Mip-NeRF 360 室内 | bonsai、counter、kitchen、room | `images_2` |
| Tanks and Temples | train、truck | `images` |
| Deep Blending | drjohnson、playroom | `images` |
| 其他 COLMAP 场景 | 使用 `generic` 参数 | `images` |

`-i` 指定图像目录。`-r` 在所选图像上**额外**下采样，默认为 1。若 `images` 中是原始分辨率的室外图像，可使用 `-i images -r 4`。如果已降为原图宽高的四分之一，请用 `-i images -r 1`，避免重复缩小。

## 4. 训练和评估

```bash
python train.py -s datasets/garden -m output/garden --seed 0
python evaluate.py -m output/garden --save-images --fps
```

默认训练 30,000 步。显存不足时可用 `--data-device cpu` 将源图像存放在主机内存中，渲染和优化仍需 CUDA。用 `CUDA_VISIBLE_DEVICES` 选择显卡。可通过 `python train.py -h` 和 `python evaluate.py -h` 查看全部参数。

| 相对训练目录的路径 | 内容 |
| --- | --- |
| `config.json` | 场景、路径、种子、模块开关及调度参数 |
| `training.json` | 分阶段耗时、峰值显存、视角顺序摘要及窗口记录 |
| `input.ply`、`cameras.json` | 初始点云和相机信息 |
| `point_cloud/iteration_30000/point_cloud.ply` | 可重新加载并渲染的最终模型 |
| `evaluation/iteration_30000/results.json` | 测试视角的平均质量指标及可选 FPS |
| `evaluation/iteration_30000/per_view.json` | 各测试视角的质量指标 |

所有配置均通过同一 FastGS 原生渲染器评估，用 8 位 RGB 图像计算 PSNR、SSIM 和 VGG-LPIPS。首次使用 LPIPS 时，若本机缺少相应权重，PyTorch 会联网下载。离线可加 `--skip-lpips`，只计算 PSNR 和 SSIM。`--fps` 先预热 10 轮，再对完整测试集计时 10 轮，计时不含图像保存与指标计算。

移动数据集后，评估时可用 `-s 新路径` 指定场景位置。重复评估会自动创建带编号的新目录，也可用 `-o` 指定新目录。导出的 PLY 用于评估，当前版本不提供恢复优化器状态的断点续训功能。

## 5. 消融实验

`--method` 对应论文中八种组件组合。

| 编号 | `--method` | IVP | WAD | Fused Adam |
| --- | --- | :---: | :---: | :---: |
| A | `fastgs` | | | |
| B | `ivp` | ✓ | | |
| C | `wad` | | ✓ | |
| D | `adam` | | | ✓ |
| E | `ivp-wad` | ✓ | ✓ | |
| F | `ivp-adam` | ✓ | | ✓ |
| G | `wad-adam` | | ✓ | ✓ |
| H | `daresplat`（默认） | ✓ | ✓ | ✓ |

```bash
# FastGS 基线
python train.py -s datasets/garden -m output/garden-fastgs --method fastgs --seed 0
python evaluate.py -m output/garden-fastgs

# 分别在 FastGS 和 DARESplat 上启用 SkipGS
for method in fastgs daresplat; do
    python train.py -s datasets/garden -m "output/garden-$method-skip" \
        --method "$method" --seed 0 --skipgs
    python evaluate.py -m "output/garden-$method-skip"
done
```

配对实验请保持图像、种子、GPU、图像存储位置和 SkipGS 设置一致。`training_seconds` 统计逐步同步后的训练循环时间，排除加载、初始化、预热、导出和评估。CUDA 浮点归约顺序会使不同运行的结果略有波动。

## 6. 代码入口

- [训练循环](daresplat/training.py) 和 [阶段调度](daresplat/schedule.py) 包含参数更新、致密化、剪枝及 SkipGS 接入。
- [CUDA 内核](daresplat/cuda/ops.cu) 和 [Python 接口](daresplat/ops.py) 实现 IVP 和融合 Adam。
- [WAD](daresplat/wad.py) 负责属性共享、梯度累积和窗口失效处理。
- [渲染接口](gaussian_renderer/__init__.py) 控制是否构造可见高斯索引。
- [自动化测试](tests/) 覆盖 CUDA 数值、梯度等价性、调度边界与端到端评估。

统计量累积至第 14,999 步，第 15,000 步仍执行第一阶段的参数更新，WAD 从第 15,001 步开始。细化阶段先按全局步数的 32 倍数更新，第 20,000 步后改为 64 倍数。剪枝会使当前窗口失效，包括与更新时点重合的第 24,000 步。第 30,000 步完成最后一次属性梯度传播，不再执行优化器更新。

## 许可

本项目基于 [FastGS](https://github.com/fastgs/FastGS) 和 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)，可选的反向跳过控制器来自 [SkipGS](https://github.com/ASU-ESIC-FAN-Lab/SkipGS)。所含 Gaussian Splatting 代码遵循[原始许可](LICENSE.md)，仅限非商业研究与评估。各组件来源和许可详见 [NOTICE.md](NOTICE.md)。仓库不包含基准数据、训练模型或评估权重。
