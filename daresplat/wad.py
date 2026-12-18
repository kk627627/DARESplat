"""Windowed Attribute Differentiation for the FastGS training renderer."""

import torch


class AttributeWindow:
    """Expose one set of activated attributes across consecutive training views.

    Pass this object to the renderer and backpropagate each view's loss as
    usual. Call flush() before the optimizer step, or discard() before
    pruning. Construct a new window after either operation.
    """

    def __init__(self, model):
        if not torch.is_grad_enabled():
            raise RuntimeError("Create an attribute window with autograd enabled.")
        self._model = model
        self._versions = self._signature()
        self._outputs = (model.get_scaling, model.get_rotation, model.get_opacity)
        # Only the activation graph survives across views. Each render gets
        # the same leaf tensors, so ordinary backward() sums their gradients.
        self._leaves = tuple(x.detach().requires_grad_() for x in self._outputs)

    def _signature(self):
        model = self._model
        return tuple((id(x), x._version) for x in (model._scaling, model._rotation, model._opacity))

    def _check(self):
        if self._leaves is None:
            raise RuntimeError("This attribute window is already closed.")
        if self._signature() != self._versions:
            raise RuntimeError("Gaussian parameters changed during the attribute window.")

    def __getattr__(self, name):
        # Positions and spherical harmonic coefficients follow the usual path.
        return getattr(self._model, name)

    @property
    def get_scaling(self):
        self._check()
        return self._leaves[0]

    @property
    def get_rotation(self):
        self._check()
        return self._leaves[1]

    @property
    def get_opacity(self):
        self._check()
        return self._leaves[2]

    def get_covariance(self, scaling_modifier=1.0):
        raise RuntimeError("WAD requires compute_cov3D_python=False.")

    def flush(self):
        """Apply the shared Jacobian transpose to the accumulated gradients."""
        self._check()
        gradients = tuple(x.grad for x in self._leaves)
        if any(g is None for g in gradients):
            raise RuntimeError("Expected gradients for scale, rotation and opacity.")
        torch.autograd.backward(self._outputs, gradients)
        self._leaves = self._outputs = None

    def discard(self):
        """Drop pending attribute gradients before FastGS replaces its parameters."""
        self._check()
        self._leaves = self._outputs = None
