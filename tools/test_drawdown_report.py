import unittest
from drawdown_report import max_drawdown

class DrawdownTests(unittest.TestCase):
    def test_recovery(self):
        self.assertAlmostEqual(max_drawdown([100, 120, 90, 150]), .25)
    def test_monotonic(self):
        self.assertEqual(max_drawdown([1, 2, 3]), 0)
    def test_new_peak(self):
        self.assertAlmostEqual(max_drawdown([100, 80, 200, 100]), .5)
    def test_invalid(self):
        for values in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                max_drawdown(values)

if __name__ == "__main__":
    unittest.main()
