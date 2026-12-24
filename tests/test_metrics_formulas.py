"""Tests de `recall`, `precision` et `f1_score` sur des comptes calculables à la main."""

import pandas as pd
import pytest

from evaluations.metrics import f1_score, precision, recall


def one(value: int) -> pd.Series:
    """Un seul groupe."""
    return pd.Series([value])


def test_recall_is_the_share_of_objects_found():
    assert recall(found=one(2), n_gt=one(3))[0] == pytest.approx(2 / 3)


def test_recall_without_objects_is_undefined():
    assert pd.isna(recall(found=one(0), n_gt=one(0))[0])


def test_precision_is_the_share_of_correct_alerts():
    assert precision(tp=one(1), fp=one(3))[0] == pytest.approx(0.25)


def test_precision_without_alerts_is_undefined():
    assert pd.isna(precision(tp=one(0), fp=one(0))[0])


def test_f1_equals_the_usual_formula():
    tp, fp, fn = one(2), one(1), one(4)
    p, r = precision(tp, fp)[0], recall(tp, tp + fn)[0]

    assert f1_score(tp, fp, fn)[0] == pytest.approx(2 * p * r / (p + r))


def test_f1_without_alerts_is_zero():
    assert f1_score(tp=one(0), fp=one(0), fn=one(3))[0] == 0


def test_f1_without_objects_nor_alerts_is_undefined():
    assert pd.isna(f1_score(tp=one(0), fp=one(0), fn=one(0))[0])


def test_each_group_is_computed_separately():
    out = recall(found=pd.Series([1, 0, 4]), n_gt=pd.Series([2, 0, 4]))

    assert out[0] == 0.5
    assert pd.isna(out[1])
    assert out[2] == 1.0
