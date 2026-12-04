import unittest
from pathlib import Path

import numpy as np

from gradient_descent import calculate_derivative, descent_path, z_function
from linear_regression import fit, load_data


class ExamplesTest(unittest.TestCase):
    def test_headerless_sample(self):
        x, y = load_data(Path(__file__).with_name("data.csv"))
        self.assertEqual(len(x), 100)
        self.assertAlmostEqual(x[0], 32.502345269453031)
        m, c = fit(x, y)
        self.assertAlmostEqual(np.mean((m * x + c - y) ** 2), 112.614810, places=5)

    def test_negative_slope(self):
        x = np.arange(-5.0, 6.0)
        np.testing.assert_allclose(fit(x, 2 - 3 * x, learning_rate=0.02), [-3, 2])

    def test_gradient_matches_finite_difference(self):
        x, y, h = 0.42, -0.25, 1e-6
        numeric = ((z_function(x+h, y)-z_function(x-h, y))/(2*h),
                   (z_function(x, y+h)-z_function(x, y-h))/(2*h))
        np.testing.assert_allclose(calculate_derivative(x, y), numeric)

    def test_trajectory(self):
        z = z_function(*descent_path())
        self.assertTrue(np.all(np.diff(z) <= 0))
        self.assertAlmostEqual(z[-1], -0.2, places=6)
