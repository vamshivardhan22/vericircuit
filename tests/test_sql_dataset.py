"""Unit tests for the 20-prompt contrastive Safe-SQL dataset schema and JSON artifact."""

from __future__ import annotations

from pathlib import Path

import pytest

from vericircuit.data.safe_sql import (
    DEFAULT_DATASET_PATH,
    SafeSQLDataset,
    build_safe_sql_20_dataset,
    load_safe_sql_dataset,
    save_safe_sql_dataset,
    validate_safe_sql_dataset,
)
from vericircuit.specs.sql_oracle import REQUIRED_INVARIANT_VIOLATIONS


def test_dataset_schema_and_all_20_pairs_validated() -> None:
    ds = build_safe_sql_20_dataset()
    report = validate_safe_sql_dataset(ds, expected_pairs=20)
    assert report["valid"] is True
    assert report["num_pairs"] == 20
    assert report["total_prompts"] == 40
    assert set(ds.category_counts().keys()) == {v.value for v in REQUIRED_INVARIANT_VIOLATIONS}
    assert set(report["split_counts"].keys()) == {"dev", "verify", "heldout_eval"}


def test_dataset_json_roundtrip(tmp_path: Path) -> None:
    ds = build_safe_sql_20_dataset()
    out_file = tmp_path / "safe_sql_20.json"
    save_safe_sql_dataset(ds, out_file)
    reloaded = load_safe_sql_dataset(out_file)
    assert isinstance(reloaded, SafeSQLDataset)
    assert reloaded == ds
    assert validate_safe_sql_dataset(reloaded, expected_pairs=20)["valid"] is True


def test_committed_dataset_artifact_exists_and_is_valid() -> None:
    assert DEFAULT_DATASET_PATH.exists(), (
        f"Missing materialized JSON dataset artifact at {DEFAULT_DATASET_PATH}"
    )
    ds = load_safe_sql_dataset(DEFAULT_DATASET_PATH)
    assert validate_safe_sql_dataset(ds, expected_pairs=20)["valid"] is True
