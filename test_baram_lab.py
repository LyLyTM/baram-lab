import unittest
from fractions import Fraction

import baram_lab as lab


class TestCensus(unittest.TestCase):
    def test_param_split(self):
        self.assertEqual(lab.dit_share(), Fraction(250, 307))
        self.assertAlmostEqual(float(lab.dit_share()) * 100, 81.43, places=2)
        self.assertEqual(lab.non_dit_params_b(), Fraction(114, 100))
        self.assertAlmostEqual(float(lab.non_dit_share()) * 100, 18.57, places=2)

    def test_avg_clip_seconds(self):
        self.assertEqual(lab.avg_real_clip_seconds(), Fraction(3312, 421))
        self.assertAlmostEqual(float(lab.avg_real_clip_seconds()), 7.87, places=2)

    def test_synth_shares(self):
        self.assertEqual(lab.synth_share_of_clips(), Fraction(56, 2161))
        self.assertAlmostEqual(float(lab.synth_share_of_clips()) * 100, 2.59, places=2)
        self.assertEqual(lab.synth_corpus_used_share(), Fraction(112, 113))
        self.assertAlmostEqual(
            float(lab.synth_corpus_used_share()) * 100, 99.12, places=2)

    def test_identity_gain_frames(self):
        self.assertEqual(lab.identity_gain(), Fraction(68, 1000))
        self.assertAlmostEqual(
            float(lab.identity_relative_gain()) * 100, 9.02, places=2)
        self.assertEqual(lab.dissimilarity_reduction(), Fraction(34, 123))
        self.assertAlmostEqual(
            float(lab.dissimilarity_reduction()) * 100, 27.64, places=2)

    def test_lpips(self):
        self.assertEqual(lab.lpips_reduction_share(), Fraction(35, 68))
        self.assertAlmostEqual(
            float(lab.lpips_reduction_share()) * 100, 51.47, places=2)
        self.assertEqual(lab.lpips_ratio(), Fraction(68, 33))

    def test_win_share_se_scenarios(self):
        self.assertAlmostEqual(
            lab.win_share_se_points(lab.WIN_SHARES[0], 100), 4.556, places=3)
        self.assertAlmostEqual(
            lab.win_share_z_vs_half(lab.WIN_SHARES[0], 100), 4.52, places=2)
        self.assertAlmostEqual(
            lab.win_share_z_vs_half(lab.WIN_SHARES[2], 100), -0.44, places=2)

    def test_longcat_near_tie_needs_large_n(self):
        self.assertAlmostEqual(lab.n_for_z(lab.WIN_SHARES[2]), 1980.46, places=1)
        # Hai thắng thương mại đạt ý nghĩa ở mẫu số nhỏ hơn nhiều
        self.assertLess(lab.n_for_z(lab.WIN_SHARES[0]), 100)
        self.assertLess(lab.n_for_z(lab.WIN_SHARES[1]), 20)

    def test_longcat_param_base_ambiguity(self):
        self.assertEqual(
            lab.longcat_params_if_base(lab.DIT_PARAMS_B), Fraction(129, 10))
        self.assertAlmostEqual(
            float(lab.longcat_params_if_base(lab.TOTAL_PARAMS_B)), 15.84, places=2)

    def test_longcat_rtf_scaling(self):
        self.assertEqual(lab.longcat_rtf_if_baram_rtf(Fraction(1, 1)),
                         Fraction(297, 5))
        self.assertEqual(lab.longcat_rtf_if_baram_rtf(Fraction(1, 3)),
                         Fraction(99, 5))

    def test_win_shares_order(self):
        a, b, c = lab.WIN_SHARES
        self.assertGreater(b, a)
        self.assertGreater(a, Fraction(1, 2))
        self.assertLess(c, Fraction(1, 2))

    def test_streams_and_steps(self):
        self.assertEqual(lab.CONCURRENT_STREAMS, 3)
        self.assertEqual(lab.STUDENT_STEPS, 3)


if __name__ == "__main__":
    unittest.main()
