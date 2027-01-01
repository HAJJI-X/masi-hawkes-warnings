import numpy as np
import pandas as pd

from data.returns import load_log_returns, mirrored_thresholds, two_tail_labels


def test_mirrored_thresholds_no_overlap():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, size=2000)
    u_L, u_R = mirrored_thresholds(r, tail_share=0.10)
    assert u_L > 0 and u_R > 0
    assert -u_R < u_L


def test_two_tail_labels_exclusive():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, size=3000)
    u_L, u_R = mirrored_thresholds(r, 0.10)
    y_L, y_R = two_tail_labels(r, u_L, u_R)
    assert not np.any((y_L > 0) & (y_R > 0))
    assert y_L.sum() > 0 and y_R.sum() > 0


def test_load_log_returns(tmp_path):
    p = tmp_path / "r.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=5, freq="B"),
            "masi_logret": [0.01, -0.02, 0.0, 0.003, -0.001],
        }
    ).to_csv(p, index=False)
    df = load_log_returns(p)
    assert list(df.columns) == ["date", "log_ret"]
    assert len(df) == 5
