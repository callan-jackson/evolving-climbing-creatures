"""
Unit tests for the stability-based fitness function (mountain_simulation.py).

This is the core anti-reward-hacking idea of the project: scoring on the
*minimum* height over the final second means a creature that flings itself
into the air and falls cannot beat one that climbs and stays put.

calculate_stable_fitness itself is pure Python, but it lives in a module that
imports PyBullet at the top. To keep the rest of the suite runnable on a bare
checkout, these tests skip themselves if PyBullet is not installed.

Run from the repo root with:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from mountain_simulation import calculate_stable_fitness
    HAVE_SIM = True
except Exception:  # pragma: no cover - depends on optional PyBullet install
    HAVE_SIM = False


@unittest.skipUnless(HAVE_SIM, "PyBullet not installed; skipping fitness tests")
class TestStableFitness(unittest.TestCase):
    def test_no_samples_scores_zero(self):
        self.assertEqual(calculate_stable_fitness([], final_pos=(0, 0, 0)), 0.0)

    def test_stable_climber_beats_a_flyer(self):
        # Both end at the same spot; the only difference is that the flyer
        # dips low at some point in its sampled window (it fell) while the
        # climber holds a steady height.
        far = (0, -8, 3.0)  # off the mountain, so no progress/proximity bonus
        flyer = calculate_stable_fitness([5.0, 5.0, 0.4], final_pos=far)
        climber = calculate_stable_fitness([3.0, 3.0, 3.0], final_pos=far)
        self.assertGreater(climber, flyer)

    def test_progress_toward_centre_is_rewarded(self):
        samples = [3.0, 3.0, 3.0]
        at_edge = calculate_stable_fitness(samples, final_pos=(0, -8, 3.0))
        at_centre = calculate_stable_fitness(samples, final_pos=(0, 0, 3.0))
        self.assertGreater(at_centre, at_edge)

    def test_fitness_is_capped_against_physics_exploits(self):
        # An absurd height (a physics glitch) must not yield unbounded fitness.
        insane = calculate_stable_fitness([100.0], final_pos=(0, 0, 100.0))
        self.assertLessEqual(insane, 8.0)

    def test_fitness_is_never_negative(self):
        below_start = calculate_stable_fitness([0.1, 0.2], final_pos=(0, -8, 0.1))
        self.assertGreaterEqual(below_start, 0.0)


if __name__ == "__main__":
    unittest.main()
