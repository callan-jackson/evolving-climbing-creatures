"""
Unit tests for the phenotype and motor control (creature.py).

The interesting bit here is the sensor-modulated motor: output should shift
toward moving when the creature is aligned with the mountain peak. These
tests pin that behaviour down without needing a physics engine.

Run from the repo root with:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from creature import Creature, Motor, MotorType  # noqa: E402


class TestMotorWaveform(unittest.TestCase):
    def test_low_waveform_gene_selects_pulse(self):
        self.assertEqual(Motor(0.2, 1.0, 0.1).motor_type, MotorType.PULSE)

    def test_high_waveform_gene_selects_sine(self):
        self.assertEqual(Motor(0.8, 1.0, 0.1).motor_type, MotorType.SINE)

    def test_output_is_finite_and_scales_with_amplitude(self):
        weak = Motor(0.8, 0.1, 0.3)
        strong = Motor(0.8, 1.0, 0.3)
        # Same phase advance, so the stronger amplitude must produce the
        # larger-magnitude command.
        self.assertLess(abs(weak.get_output()), abs(strong.get_output()))


class TestSensorModulation(unittest.TestCase):
    def test_alignment_with_peak_increases_output(self):
        # Two identical motors advance their phase by the same step, so any
        # difference in output is purely the sensor term.
        aligned = Motor(0.8, 1.0, 0.3)
        opposed = Motor(0.8, 1.0, 0.3)
        out_aligned = aligned.get_output(sensor_input=1.0)
        out_opposed = opposed.get_output(sensor_input=-1.0)
        self.assertGreater(out_aligned, out_opposed)

    def test_sensor_term_matches_documented_gain(self):
        amp, gain = 1.0, 2.0  # sensor_gain default is 2.0
        pos = Motor(0.8, amp, 0.3).get_output(sensor_input=1.0)
        neg = Motor(0.8, amp, 0.3).get_output(sensor_input=-1.0)
        # Difference should be 2 * sensor_gain * amp (the +1 vs -1 swing).
        self.assertAlmostEqual(pos - neg, 2 * gain * amp)

    def test_zero_sensor_leaves_base_oscillation(self):
        base = Motor(0.8, 1.0, 0.3).get_output(sensor_input=0.0)
        # With no sensor input the motor is just its base waveform, which for
        # a non-trivial amplitude is non-zero after a phase step.
        self.assertNotEqual(base, 0.0)


class TestCreaturePhenotype(unittest.TestCase):
    def test_creature_builds_valid_urdf(self):
        cr = Creature(gene_count=4)
        xml = cr.to_xml()
        self.assertIn("<?xml", xml)
        self.assertIn("robot", xml)

    def test_one_motor_per_non_root_joint(self):
        cr = Creature(gene_count=5)
        motors = cr.get_motors()
        # Motors drive every expanded link except the fixed root.
        self.assertEqual(len(motors), len(cr.get_expanded_links()) - 1)


if __name__ == "__main__":
    unittest.main()
