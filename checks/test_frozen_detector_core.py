"""Small deterministic implementation checks; NOT full benchmark reproduction."""
import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import frozen_detector_core as core

class FrozenDetectorCoreSmoke(unittest.TestCase):
    def test_multichannel_candidate_shapes_and_metric(self):
        rng=np.random.default_rng(17)
        x=rng.standard_normal((128,3));x[23,0]+=8
        y=np.zeros(128,dtype=int);y[23]=1
        s=core.score_operators(x)
        self.assertEqual(set(s),set(core.OPERATOR_CARDS))
        for operator,scores in s.items():
            with self.subTest(operator=operator):
                self.assertEqual(np.shape(scores),(128,))
                self.assertTrue(np.isfinite(scores).all())
                self.assertAlmostEqual(core.average_precision(y,scores),float(average_precision_score(y,scores)),places=13)
    def test_no_positive_undefined(self):
        self.assertIsNone(core.average_precision(np.zeros(20,dtype=int),np.arange(20,dtype=float)))
    def test_single_channel_rank_zero(self):
        x = np.arange(100, dtype=float).reshape(-1, 1)
        scores = core.score_operators(x)
        standardized = core.standardize(x)
        expected = (standardized[:, 0] - standardized[:, 0].mean()) ** 2
        np.testing.assert_allclose(scores["pca_reconstruction"], expected, atol=1e-12)

    def test_csv_loader_tail_and_nonfinite_imputation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.csv"
            path.write_text(
                "timestamp,alpha,beta,label\n1,2,4,0\n2,3,5,0\n"
                "3,4,inf,0\n4,5,7,1\n5,6,10,0\n",
                encoding="utf-8",
            )
            x, y, meta = core.load_series(path, max_rows=4)
        self.assertEqual(meta["sensor_columns"], ["alpha", "beta"])
        self.assertEqual(meta["window_start"], 1)
        self.assertEqual(meta["imputed_nonfinite_cells"], 1)
        np.testing.assert_array_equal(y, [0, 0, 1, 0])
        np.testing.assert_allclose(x[:, 1], [5, 7, 7, 10])


if __name__=='__main__':unittest.main()
