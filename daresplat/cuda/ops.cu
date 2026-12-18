#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 256;

// Each Gaussian owns exactly one slot in all four buffers.
__global__ void update_statistics(int n, const int* radii, const float* gradient,
                                  float* max_radius, float* grad_sum,
                                  float* abs_grad_sum, float* observations) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || radii[i] <= 0) return;

    // The rasterizer accumulates the last pair from absolute pixel gradients.
    const float* g = gradient + 4ULL * i;
    max_radius[i] = fmaxf(max_radius[i], static_cast<float>(radii[i]));
    grad_sum[i] += sqrtf(g[0] * g[0] + g[1] * g[1]);
    abs_grad_sum[i] += sqrtf(g[2] * g[2] + g[3] * g[3]);
    observations[i] += 1.0f;
}

// Dense Adam for the main FastGS parameter groups (betas = 0.9, 0.999).
__global__ void update_adam(int n, float* param, const float* grad,
                            float* first, float* second,
                            float scale, float correction, float eps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = grad[i];
    const float m = __fmaf_rn(g, 0.1f, __fmul_rn(0.9f, first[i]));
    const float v = __fmaf_rn(0.001f * g, g, __fmul_rn(0.999f, second[i]));
    first[i] = m;
    second[i] = v;
    param[i] += (scale * m) / (sqrtf(v) / correction + eps);
}

const char* launch_error() {
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
}  // namespace

extern "C" const char* ivp(int n, const int* radii, const float* gradient,
                           float* max_radius, float* grad_sum,
                           float* abs_grad_sum, float* observations,
                           cudaStream_t stream) {
    if (n == 0) return nullptr;
    update_statistics<<<1 + (n - 1) / kThreads, kThreads, 0, stream>>>(
        n, radii, gradient, max_radius, grad_sum, abs_grad_sum, observations);
    return launch_error();
}

extern "C" const char* dense_adam(int n, float* param, const float* grad,
                                  float* first, float* second, float scale,
                                  float correction, float eps, cudaStream_t stream) {
    if (n == 0) return nullptr;
    update_adam<<<1 + (n - 1) / kThreads, kThreads, 0, stream>>>(
        n, param, grad, first, second, scale, correction, eps);
    return launch_error();
}
