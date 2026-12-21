"""Tests des fonctions utilitaires de run_evaluation (seuils par modèle, classes de conditions)."""

import pandas as pd
import pytest

from run_evaluation import SLICES, add_condition_bins, as_thresholds


def test_single_threshold_applies_to_both_models():
    assert as_thresholds(0.5) == {"baseline": 0.5, "candidate": 0.5}


def test_per_model_thresholds_are_kept():
    assert as_thresholds({"baseline": 0.5, "candidate": 0.71, "other": 1}) == \
        {"baseline": 0.5, "candidate": 0.71}


def test_missing_model_threshold_is_an_error():
    with pytest.raises(KeyError):
        as_thresholds({"baseline": 0.5})


def test_condition_bins():
    table = pd.DataFrame({"gsd_m": [0.3, 0.35, 0.48, 0.6], "off_nadir_deg": [5, 10, 15, 30],
                          "snow_cover_pct": [0.0, 0.1, 20.0, 90.0],
                          "cloud_haze_pct": [0.0, 5.0, 20.5, 60.0]})

    out = add_condition_bins(table)

    assert list(out["gsd"]) == ["≤ 0.35 m", "≤ 0.35 m", "0.35–0.5 m", "> 0.5 m"]
    assert list(out["off_nadir"]) == ["≤ 10°", "≤ 10°", "10–20°", "> 20°"]
    assert list(out["snow"]) == ["0 %", "0–20 %", "0–20 %", "> 20 %"]  # 0 exactement = sans neige
    assert list(out["cloud"]) == ["0 %", "0–20 %", "> 20 %", "> 20 %"]
    assert set(SLICES) >= {"provider", "satellite", "gsd", "off_nadir", "snow", "cloud"}


def test_condition_bins_do_not_modify_input():
    table = pd.DataFrame({"gsd_m": [0.3], "off_nadir_deg": [5], "snow_cover_pct": [0.0],
                          "cloud_haze_pct": [0.0]})

    add_condition_bins(table)

    assert list(table.columns) == ["gsd_m", "off_nadir_deg", "snow_cover_pct", "cloud_haze_pct"]
