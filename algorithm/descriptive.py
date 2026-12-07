"""Descriptive statistics of the current snapshot, without missing-value imputation."""

from dataclasses import dataclass

import pandas as pd

from algorithm.aggregations import CONTINUOUS_FIELDS
from algorithm.dataset import Dataset
from algorithm.features import negative_mask, positive_mask
from algorithm.schema import CATEGORY_LABELS, COLUMNS


@dataclass(frozen=True)
class FullStatistics:
    group_counts: dict[str, int]
    continuous: pd.DataFrame
    categorical: pd.DataFrame
    missing: pd.DataFrame
    dataset_fingerprint: str


def build_full_statistics(dataset: Dataset) -> FullStatistics:
    frame = dataset.frame
    groups = {
        "all": frame,
        "positive": frame.loc[positive_mask(frame)],
        "negative": frame.loc[negative_mask(frame)],
    }
    continuous, categorical, missing = [], [], []
    for group, subset in groups.items():
        for spec in COLUMNS:
            values = subset[spec.name].dropna()
            n = int(len(values))
            missing.append({
                "key": spec.name, "group": group, "valid": n,
                "missing": len(subset) - n,
                "missing_percent": (len(subset) - n) / len(subset) * 100 if len(subset) else None,
            })
        for key, _, _ in CONTINUOUS_FIELDS:
            values = subset[key].dropna()
            n = int(len(values))
            continuous.append({
                "key": key, "group": group, "valid": n, "missing": len(subset) - n,
                "mean": float(values.mean()) if n else None,
                "std": float(values.std(ddof=1)) if n > 1 else None,
                "median": float(values.median()) if n else None,
                "q1": float(values.quantile(0.25)) if n else None,
                "q3": float(values.quantile(0.75)) if n else None,
                "minimum": float(values.min()) if n else None,
                "maximum": float(values.max()) if n else None,
            })
        for key, labels in CATEGORY_LABELS.items():
            values = subset[key].dropna()
            codes = sorted(set(labels) | set(int(value) for value in frame[key].dropna().unique()))
            for code in codes:
                count = int((values == code).sum())
                categorical.append({
                    "key": key, "group": group,
                    "label": f"{code}：{labels.get(code, '未定义编码')}",
                    "count": count, "denominator": len(values),
                    "percent": count / len(values) * 100 if len(values) else None,
                })
            categorical.append({
                "key": key, "group": group, "label": "缺失",
                "count": len(subset) - len(values), "denominator": len(subset),
                "percent": (len(subset) - len(values)) / len(subset) * 100 if len(subset) else None,
            })
    return FullStatistics(
        group_counts={name: len(subset) for name, subset in groups.items()},
        continuous=pd.DataFrame(continuous),
        categorical=pd.DataFrame(categorical),
        missing=pd.DataFrame(missing),
        dataset_fingerprint=dataset.fingerprint,
    )
