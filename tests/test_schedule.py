"""Regression checks for the off-by-one and pruning boundaries in Algorithm 1."""

import unittest
from collections import Counter

from daresplat.schedule import Schedule


class ScheduleTests(unittest.TestCase):
    def test_stage_boundary(self):
        plan = Schedule()
        self.assertTrue(plan.accumulate(14999))
        self.assertFalse(plan.accumulate(15000))
        self.assertTrue(plan.update(15000))
        self.assertFalse(plan.refinement(15000))
        self.assertTrue(plan.refinement(15001))
        self.assertFalse(plan.update(15001))
        self.assertEqual(next(t for t in range(15001, 15100) if plan.update(t)), 15008)

    def test_global_update_period_and_pruning(self):
        plan = Schedule()
        self.assertTrue(plan.update(20000))
        self.assertTrue(plan.update(20032))
        self.assertFalse(plan.update(20064))
        self.assertEqual(plan.window_end(24000), "prune")
        self.assertTrue(plan.update(24000))
        self.assertFalse(plan.update(30000))
        self.assertEqual(plan.window_end(30000), "final")

    def test_reference_counts(self):
        plan = Schedule()
        refinement = range(plan.cutoff + 1, plan.iterations + 1)
        ends = Counter(plan.window_end(t) for t in refinement)
        self.assertEqual(ends["prune"], 4)
        self.assertEqual(ends["update"], 312)
        self.assertEqual(ends["final"], 1)
        self.assertEqual(len(refinement) - ends[None], 317)
        self.assertEqual([t for t in refinement if plan.update(t) and plan.prune(t)], [24000])


if __name__ == "__main__":
    unittest.main()
