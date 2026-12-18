"""CPU checks for per-view differentiation and window boundaries."""

import unittest

import torch
from torch import nn

from daresplat.wad import AttributeWindow


class Gaussians(nn.Module):
    """Small CPU model with the same activation functions as FastGS."""

    def __init__(self):
        super().__init__()
        values = torch.linspace(-0.9, 0.8, 24, dtype=torch.float64).view(6, 4)
        self._scaling = nn.Parameter(values[:, :3].clone())
        self._rotation = nn.Parameter(values.clone())
        self._opacity = nn.Parameter(values[:, 3:].clone())
        self.get_xyz = nn.Parameter(values[:, 1:].clone())

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return nn.functional.normalize(self._rotation)

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)


def view_loss(model, view):
    # Vary upstream gradients and include a direct path to positions.
    rgb = model.get_scaling * model.get_rotation[:, :3] + model.get_xyz
    return (model.get_opacity * rgb - view).square().mean()


class AttributeWindowTests(unittest.TestCase):
    def test_matches_per_view_backward(self):
        reference, model = Gaussians(), Gaussians()
        window = AttributeWindow(model)
        scale = window.get_scaling
        for view in (0.25, 0.9, -0.5):
            self.assertIs(window.get_scaling, scale)
            view_loss(reference, view).backward()
            view_loss(window, view).backward()
            for param in (model._scaling, model._rotation, model._opacity):
                self.assertIsNone(param.grad)
            torch.testing.assert_close(model.get_xyz.grad, reference.get_xyz.grad)
        # Training closes windows inside its no_grad optimizer block.
        with torch.no_grad():
            window.flush()
        for param, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(param.grad, expected.grad, rtol=1e-12, atol=1e-12)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            window.flush()

    def test_discard_drops_accumulated_gradients(self):
        model = Gaussians()
        window = AttributeWindow(model)
        view_loss(window, 0.5).backward()
        window.discard()
        self.assertIsNone(model._scaling.grad)
        self.assertIsNone(model._rotation.grad)
        self.assertIsNone(model._opacity.grad)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            window.flush()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            _ = window.get_rotation

    def test_rejects_parameter_change_or_replacement(self):
        for replace in (False, True):
            with self.subTest(replace=replace):
                model = Gaussians()
                window = AttributeWindow(model)
                view_loss(window, 0.5).backward()
                if replace:
                    model._rotation = nn.Parameter(model._rotation.detach().clone())
                else:
                    with torch.no_grad():
                        model._opacity.add_(0.1)
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    window.flush()

    def test_empty_window_cannot_propagate(self):
        window = AttributeWindow(Gaussians())
        with self.assertRaisesRegex(RuntimeError, "Expected gradients"):
            window.flush()
        window.discard()


if __name__ == "__main__":
    unittest.main()
