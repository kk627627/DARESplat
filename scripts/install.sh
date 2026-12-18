#!/usr/bin/env bash
# Build the native FastGS dependencies in the active Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${CUDA_HOME:-}" ]]; then
    command -v nvcc >/dev/null || { echo "Install the CUDA toolkit and set CUDA_HOME." >&2; exit 1; }
    CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
fi
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}"
"$CUDA_HOME/bin/nvcc" --version
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("A visible CUDA GPU and a CUDA-enabled PyTorch build are required.")
print("Building with PyTorch", torch.__version__, "for", torch.cuda.get_device_name())
PY
# Avoid build products in the source tree and stale extension objects on reinstalls.
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp -R submodules "$work/"
python -m pip install --no-build-isolation --no-deps --force-reinstall --no-cache-dir \
    "$work/submodules/diff-gaussian-rasterization_fastgs" \
    "$work/submodules/simple-knn" "$work/submodules/fused-ssim"
python -c 'import torch, diff_gaussian_rasterization_fastgs, simple_knn._C, fused_ssim'
python -m daresplat.ops
