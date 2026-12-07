import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import data_sources
from build_nn_dataset import (
    DRIVERS,
    EXCLUDED_NN_TARGETS,
    _build_real_splits,
    _detect_on_prefix,
    _driver_matrix,
    _prefix_lengths,
    _temporal_slices,
)


class CrossRateTests(unittest.TestCase):
    def test_ruble_cancels_in_the_cross(self):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        rows = []
        for ts, usd, eur, cny in (
            (idx[0], 90.0, 100.0, 12.0),
            (idx[1], 100.0, 100.0, 12.0),
        ):
            for sid, value in (("USD/RUB", usd), ("EUR/RUB", eur), ("CNY/RUB", cny)):
                rows.append({"timestamp": ts, "value": value, "series_id": sid, "source": "cbr"})
        cbr = pd.DataFrame(rows).set_index("timestamp")
        crosses = data_sources.build_fx_crosses(cbr)
        eur_usd = crosses[crosses["series_id"] == "EUR/USD"]["value"].tolist()
        usd_cny = crosses[crosses["series_id"] == "USD/CNY"]["value"].tolist()
        self.assertEqual(eur_usd, [100.0 / 90.0, 1.0])
        self.assertEqual(usd_cny, [90.0 / 12.0, 100.0 / 12.0])

    def test_rub_shock_does_not_move_the_cross(self):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        rows = []
        for ts, scale in ((idx[0], 1.0), (idx[1], 1.2)):
            for sid, value in (("USD/RUB", 90.0 * scale), ("EUR/RUB", 100.0 * scale), ("CNY/RUB", 12.0 * scale)):
                rows.append({"timestamp": ts, "value": value, "series_id": sid, "source": "cbr"})
        crosses = data_sources.build_fx_crosses(pd.DataFrame(rows).set_index("timestamp"))
        eur_usd = crosses[crosses["series_id"] == "EUR/USD"]["value"].to_numpy()
        self.assertAlmostEqual(eur_usd[0], eur_usd[1])


class PanelWindowTests(unittest.TestCase):
    def test_excluded_targets_are_the_duplicate_ruble_legs(self):
        self.assertEqual(EXCLUDED_NN_TARGETS, {"EUR_RUB", "CNY_RUB", "EUR_CNY"})

    def test_driver_return_uses_only_past_prices(self):
        name, sid = DRIVERS[0]
        prices = {
            name: pd.Series(
                [100.0, 110.0, 121.0],
                index=pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-04"]),
            )
        }
        index = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
        matrix = _driver_matrix(index, "USD_RUB", prices)
        self.assertAlmostEqual(matrix[0, 0], 0.0)
        self.assertAlmostEqual(matrix[1, 0], 0.0)
        self.assertAlmostEqual(matrix[2, 0], np.log(1.1), places=5)
        self.assertAlmostEqual(matrix[3, 0], np.log(1.1), places=5)

    def test_target_does_not_copy_itself_into_a_driver_channel(self):
        name, sid = DRIVERS[3]
        prices = {name: pd.Series([100.0, 110.0], index=pd.to_datetime(["2024-01-01", "2024-01-02"]))}
        matrix = _driver_matrix(pd.to_datetime(["2024-01-01", "2024-01-02"]), sid, prices)
        self.assertTrue(np.all(matrix[:, 3] == 0.0))

    def test_train_prefix_stops_before_validation_prices(self):
        lengths = _prefix_lengths(1696, 200)
        slices = _temporal_slices(1696 - 200 + 1, 200)
        self.assertEqual(lengths["train"], slices["train"].stop + 200 - 1)
        self.assertLess(lengths["train"], lengths["val"])
        self.assertLess(lengths["val"], lengths["test"])
        self.assertEqual(lengths["test"], 1696)

    def test_train_labels_do_not_use_a_break_that_happens_in_the_test_prefix(self):
        n, window = 500, 40
        level = np.full(n, 100.0)
        level[420:] = 180.0
        idx = pd.date_range("2020-01-01", periods=n, freq="D")
        frame = pd.DataFrame({"value": level, "is_outlier": 0}, index=idx)
        prefix = _prefix_lengths(n, window)["train"]
        self.assertLess(prefix, 420)
        full_cps = _detect_on_prefix(frame, n, "USD_RUB")
        train_cps = _detect_on_prefix(frame, prefix, "USD_RUB")
        self.assertTrue(any(cp >= 400 for cp in full_cps))
        self.assertTrue(all(cp < prefix for cp in train_cps))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            frame.to_csv(folder / "USD_RUB.csv", index_label="timestamp")
            meta = {"series_id": "USD_RUB", "kind": "real", "path": folder / "USD_RUB.csv"}
            with patch("build_nn_dataset._driver_matrix", return_value=np.zeros((n, len(DRIVERS)))):
                built = _build_real_splits(meta, window, 180, {})
        y_tau, mask = built["train"][1], built["train"][3]
        train_stop = _temporal_slices(n - window + 1, window)["train"].stop
        for pos in range(train_stop):
            if mask[pos] != 1:
                continue
            t = pos + window - 1
            self.assertLess(t + int(y_tau[pos]), prefix)

    def test_temporal_holdout_keeps_a_window_gap_before_the_test(self):
        window = 20
        slices = _temporal_slices(200, window)
        self.assertLessEqual(slices["train"].stop + window, slices["val"].start)
        self.assertLessEqual(slices["val"].stop + window, slices["test"].start)
        self.assertEqual(slices["test"].start, 160)
