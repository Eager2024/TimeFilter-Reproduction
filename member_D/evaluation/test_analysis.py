import unittest
from pathlib import Path
import numpy as np
from analyze import summarize,verify

class Check(unittest.TestCase):
    def test_single(self):
        r=summarize({('TimeFilter',96):{2021:[.369,.4]}})[0]
        self.assertEqual(r['mse_sd'],'')
        self.assertAlmostEqual(r['mse_abs_delta'],.001)
        self.assertAlmostEqual(r['mse_delta'],-.001)
    def test_paired(self):
        r=summarize({('TimeFilter',192):{1:[.41,.43],2:[.42,.43],3:[.43,.43]}})[0]
        self.assertAlmostEqual(r['mse_sd'],.01)
        self.assertAlmostEqual(r['mse'],.42)
    def test_bad_data(self):
        with self.assertRaises(ValueError):
            verify(Path('.'),dict(h=96,data_sha256='a',n=2785),None,'b')

if __name__=='__main__':
    unittest.main()
