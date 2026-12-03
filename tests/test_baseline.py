"""Regression tests for baseline output publication safeguards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_baseline  # noqa: E402


def write_partial_files(directory: Path, records: list[dict], predictions: list[str]):
    meta_path = directory / "run.jsonl.partial"
    pred_path = directory / "run.sql.partial"
    meta_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    pred_path.write_text("".join(prediction + "\n" for prediction in predictions), encoding="utf-8")
    return pred_path, meta_path


def test_publish_prediction_files_requires_matching_rows_and_indices(tmp_path):
    records = [
        {"index": 4, "pred_sql": "SELECT 1;"},
        {"index": 5, "pred_sql": ""},
    ]
    partial_pred, partial_meta = write_partial_files(
        tmp_path, records, ["SELECT 1;", "__NO_PREDICTION__"]
    )
    pred_path = tmp_path / "run.sql"
    meta_path = tmp_path / "run.jsonl"

    count = run_baseline.publish_prediction_files(
        partial_pred, partial_meta, pred_path, meta_path, [4, 5]
    )

    assert count == 2
    assert pred_path.read_text(encoding="utf-8").splitlines() == ["SELECT 1;", "__NO_PREDICTION__"]
    assert meta_path.exists()
    assert not partial_pred.exists()
    assert not partial_meta.exists()


@pytest.mark.parametrize(
    "records,predictions,expected_indices",
    [
        ([{"index": 4, "pred_sql": "SELECT 1;"}], ["SELECT 1;", "SELECT 2;"], [4]),
        ([{"index": 5, "pred_sql": "SELECT 1;"}], ["SELECT 1;"], [4]),
        ([{"index": 4, "pred_sql": "SELECT 1;"}], ["SELECT 2;"], [4]),
    ],
)
def test_publish_prediction_files_rejects_incomplete_or_misaligned_output(
    tmp_path, records, predictions, expected_indices
):
    partial_pred, partial_meta = write_partial_files(tmp_path, records, predictions)

    with pytest.raises(ValueError):
        run_baseline.publish_prediction_files(
            partial_pred,
            partial_meta,
            tmp_path / "run.sql",
            tmp_path / "run.jsonl",
            expected_indices,
        )

    assert partial_pred.exists()
    assert partial_meta.exists()


@pytest.mark.parametrize(
    "dtype,expected",
    [("fp16", "float16"), ("bf16", "bfloat16")],
)
def test_model_load_precision(dtype, expected):
    load_kwargs = run_baseline.build_model_load_kwargs(dtype)

    assert str(load_kwargs["dtype"]).endswith(expected)
    assert "quantization_config" not in load_kwargs


def test_nf4_quantization_is_opt_in(monkeypatch):
    captured = {}

    def fake_config(**kwargs):
        captured.update(kwargs)
        return "nf4-config"

    monkeypatch.setattr(run_baseline, "BitsAndBytesConfig", fake_config)
    load_kwargs = run_baseline.build_model_load_kwargs("nf4")

    assert load_kwargs["quantization_config"] == "nf4-config"
    assert captured["load_in_4bit"] is True
    assert captured["bnb_4bit_quant_type"] == "nf4"
