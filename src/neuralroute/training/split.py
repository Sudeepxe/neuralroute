"""Grouped, stratified train/validation/test splitting.

Splitting happens on unique `request_id`s (the group), stratified by
`task_type`, so all rows for a given request (one per candidate model) land
in the same split — this is what prevents train/test leakage (section 9).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def split_dataset(
    frame: pd.DataFrame,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    assert 0 < train_frac < 1 and 0 <= val_frac < 1 and train_frac + val_frac < 1

    unique = frame[["request_id", "task_type"]].drop_duplicates(subset="request_id")
    train_ids, temp_ids = train_test_split(
        unique["request_id"],
        train_size=train_frac,
        random_state=seed,
        stratify=unique["task_type"],
    )
    temp_mask = unique["request_id"].isin(temp_ids)
    temp_unique = unique[temp_mask]
    remaining_frac = 1 - train_frac
    val_share_of_remaining = val_frac / remaining_frac
    val_ids, test_ids = train_test_split(
        temp_unique["request_id"],
        train_size=val_share_of_remaining,
        random_state=seed,
        stratify=temp_unique["task_type"],
    )

    train_df = frame[frame["request_id"].isin(train_ids)].reset_index(drop=True)
    val_df = frame[frame["request_id"].isin(val_ids)].reset_index(drop=True)
    test_df = frame[frame["request_id"].isin(test_ids)].reset_index(drop=True)

    assert set(train_df["request_id"]).isdisjoint(set(val_df["request_id"]))
    assert set(train_df["request_id"]).isdisjoint(set(test_df["request_id"]))
    assert set(val_df["request_id"]).isdisjoint(set(test_df["request_id"]))

    return DatasetSplit(train=train_df, validation=val_df, test=test_df)
