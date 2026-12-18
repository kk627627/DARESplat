"""Numerical checks for the two FastGS score normalizations."""

import unittest

import torch

from utils.fast_utils import get_loss, normalize_scores


class ScoreTests(unittest.TestCase):
    def test_constant_errors(self):
        image = torch.ones(3, 10, 12)
        errors = get_loss(image, torch.zeros_like(image))
        self.assertTrue(torch.equal(errors, torch.zeros_like(errors)))
        weights = 1 / (1e-6 + 1 - normalize_scores(torch.full((5,), 2.0)))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue((weights > 0).all())

    def test_nonconstant_scores(self):
        x = torch.tensor([2.0, 4.0, 5.0, 6.0])
        expected = (x - x.min()) / (x.max() - x.min())
        self.assertTrue(torch.equal(normalize_scores(x), expected))


if __name__ == "__main__":
    unittest.main()
