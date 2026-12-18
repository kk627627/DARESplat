"""GPU checks against indexed statistics updates and PyTorch Adam."""

from types import SimpleNamespace
import unittest

import torch

from daresplat.ops import fused_adam_step, load_kernels, update_statistics


def buffers(n):
    return SimpleNamespace(
        max_radii2D=torch.zeros(n, device="cuda"),
        xyz_gradient_accum=torch.zeros(n, 1, device="cuda"),
        xyz_gradient_accum_abs=torch.zeros(n, 1, device="cuda"),
        denom=torch.zeros(n, 1, device="cuda"),
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for kernel tests")
class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_kernels()

    def test_ivp_matches_indexed_statistics(self):
        n = 515  # Exercise a partially occupied final block.
        with torch.cuda.stream(torch.cuda.Stream()):
            actual, expected = buffers(n), buffers(n)
            for view in range(3):
                radii = (torch.arange(n, device="cuda", dtype=torch.int32) + view) % 5
                gradient = torch.linspace(-1, view + 1, 4 * n, device="cuda").view(n, 4)
                update_statistics(actual, radii, gradient)
                idx = (radii > 0).nonzero().flatten()
                expected.max_radii2D[idx] = torch.maximum(
                    expected.max_radii2D[idx], radii[idx].float()
                )
                expected.xyz_gradient_accum[idx] += gradient[idx, :2].norm(dim=1, keepdim=True)
                expected.xyz_gradient_accum_abs[idx] += gradient[idx, 2:].norm(dim=1, keepdim=True)
                expected.denom[idx] += 1
            for name, result in vars(actual).items():
                torch.testing.assert_close(result, getattr(expected, name))

    def test_ivp_empty_and_invalid_inputs(self):
        radii = torch.empty(0, device="cuda", dtype=torch.int32)
        gradient = torch.empty(0, 4, device="cuda")
        update_statistics(buffers(0), radii, gradient)
        for r, g in [(radii.float(), gradient), (radii, gradient[:, :2]), (radii, None)]:
            with self.assertRaises(ValueError):
                update_statistics(buffers(0), r, g)

    def test_fused_adam_with_lazy_state_and_missing_gradients(self):
        # Include a transposed matrix and distinct learning rates per group.
        def make_optimizer():
            params = [
                torch.nn.Parameter(torch.zeros(5, 3, device="cuda")),
                torch.nn.Parameter(torch.ones(4, 5, device="cuda").t()),
            ]
            optimizer = torch.optim.Adam(
                [{"params": [p], "lr": 0.001 * (i + 1)} for i, p in enumerate(params)], eps=1e-15
            )
            return params, optimizer

        model, fused = make_optimizer()
        reference, native = make_optimizer()
        for step in range(9):
            for i, (p, q) in enumerate(zip(model, reference)):
                grad = torch.linspace(-0.2, 0.7, p.numel(), device="cuda").view(p.shape)
                if i == 1 and step in (0, 4):
                    p.grad = q.grad = None
                else:
                    p.grad = q.grad = grad.sin() * (step - 2)
            fused_adam_step(fused)
            native.step()
            for p, q in zip(model, reference):
                torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    if key in native.state[q]:
                        torch.testing.assert_close(fused.state[p][key], native.state[q][key])

    def test_fused_adam_rejects_nonstandard_settings(self):
        p = torch.nn.Parameter(torch.ones(4, device="cuda"))
        optimizer = torch.optim.Adam([p], weight_decay=0.1)
        with self.assertRaises(ValueError):
            fused_adam_step(optimizer)


if __name__ == "__main__":
    unittest.main()
