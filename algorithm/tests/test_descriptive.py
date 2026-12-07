"""Full statistics preserve group denominators, missingness and undefined values."""

from dataclasses import replace
import unittest

import pandas as pd

from algorithm.dataset import load_dataset
from algorithm.descriptive import build_full_statistics
from algorithm.schema import COLUMNS


class FullStatisticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.statistics = build_full_statistics(cls.dataset)

    def test_all_columns_and_groups_are_covered(self):
        stats = self.statistics
        self.assertEqual(stats.group_counts, {"all": 303, "positive": 139, "negative": 164})
        self.assertEqual(len(stats.continuous), 15)
        self.assertEqual(len(stats.missing), 42)
        keys = set(stats.continuous["key"]) | set(stats.categorical["key"])
        self.assertEqual(keys, {spec.name for spec in COLUMNS})
        self.assertEqual(stats.dataset_fingerprint, self.dataset.fingerprint)

    def test_continuous_values_match_raw_groups(self):
        table = self.statistics.continuous.set_index(["key", "group"])
        values = self.dataset.frame.loc[self.dataset.frame.target > 0, "thalach"]
        row = table.loc[("thalach", "positive")]
        self.assertEqual(row["valid"], len(values))
        for name, expected in (
            ("mean", values.mean()), ("std", values.std(ddof=1)),
            ("median", values.median()), ("q1", values.quantile(0.25)),
            ("q3", values.quantile(0.75)), ("minimum", values.min()), ("maximum", values.max()),
        ):
            self.assertAlmostEqual(row[name], expected, msg=name)

    def test_category_proportions_exclude_missing_values(self):
        table = self.statistics.categorical
        counts = table[(table.key == "ca") & (table.group == "all")].set_index("label")
        self.assertEqual(counts.loc["缺失", "count"], 4)
        self.assertEqual(counts.loc["缺失", "denominator"], 303)
        self.assertEqual(counts.loc["0：0 根", "denominator"], 299)
        self.assertAlmostEqual(counts.loc["缺失", "percent"], 4 / 303 * 100)
        self.assertEqual(counts.drop(index="缺失")["count"].sum(), 299)

    def test_empty_group_and_single_row_do_not_invent_statistics(self):
        frame = self.dataset.frame.iloc[[0]].copy()
        frame["target"] = 0
        frame["ca"] = float("nan")
        stats = build_full_statistics(replace(self.dataset, frame=frame))
        continuous = stats.continuous.set_index(["key", "group"])
        self.assertTrue(pd.isna(continuous.loc[("age", "all"), "std"]))
        self.assertTrue(pd.isna(continuous.loc[("age", "positive"), "mean"]))
        positive = stats.categorical[stats.categorical.group == "positive"]
        self.assertTrue(positive["percent"].isna().all())
        ca = stats.categorical[(stats.categorical.key == "ca") & (stats.categorical.group == "all")]
        self.assertEqual(ca.loc[ca.label == "缺失", "percent"].iloc[0], 100)
        self.assertTrue(ca.loc[ca.label != "缺失", "percent"].isna().all())

    def test_unknown_imported_codes_remain_visible(self):
        frame = self.dataset.frame.iloc[:2].copy()
        frame.loc[frame.index[0], "thal"] = 0
        stats = build_full_statistics(replace(self.dataset, frame=frame))
        thal = stats.categorical[(stats.categorical.key == "thal") & (stats.categorical.group == "all")]
        self.assertIn("0：未定义编码", thal.label.tolist())
        self.assertEqual(thal.loc[thal.label == "0：未定义编码", "count"].iloc[0], 1)


if __name__ == "__main__":
    unittest.main()
