import unittest
import numpy as np
import numpy as np
import pandas as pd
from learning import *

def series(n=250):
    return pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(42).normal(0, 0.01, n))))

def test_no_future_features():
    p = series()
    a, _ = features(p)
    b, _ = features(p[:150])
    pd.testing.assert_frame_equal(a.iloc[:150], b)

def test_target():
    p = series()
    _, y = features(p, 5)
    np.testing.assert_allclose(y.iloc[25], p.iloc[30] / p.iloc[25] - 1, rtol=1e-06, atol=1e-12)
    assert y.tail(5).isna().all()

def test_purge():
    for tr, te in folds(100, 30, 10, 5):
        assert tr[-1] + 5 < te[0]

def test_nonoverlapping():
    a = np.concatenate([te for tr, te in folds(100, 30, 10, 3)])
    assert len(a) == len(set(a))

def test_pipeline():
    result, p = walk_forward(series(), min_train=100, test_size=50)
    assert set(result['metrics']) == {'zero', 'mean', 'ridge', 'random_forest', 'gradient_boosting'}
    assert p.index.is_unique and np.isfinite(p).all().all()
    assert result['metrics']['zero']['r2_vs_zero'] == 0

def test_invalid():
    with unittest.TestCase().assertRaises(ValueError):
        features([100, 0, 110])

def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f))
