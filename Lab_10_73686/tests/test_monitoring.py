import numpy as np

from app.monitoring import (append_jsonl, check_drift, population_stability_index, read_jsonl,
                            should_retrain)


def samples(seed=0):
    rng = np.random.default_rng(seed)
    reference = rng.normal(0.29, 0.06, 10000)
    return rng, reference


def test_no_drift_gives_no_alert():
    rng, reference = samples()
    recent = rng.normal(0.29, 0.06, 500)
    result = check_drift(reference, recent)
    assert result["alert"] is False
    assert result["ks_p_value"] >= 0.01
    assert result["psi"] <= 0.2


def test_shifted_inputs_give_alert():
    rng, reference = samples()
    recent = rng.normal(0.29 + 0.15, 0.06, 500)
    result = check_drift(reference, recent)
    assert result["alert"] is True
    assert result["ks_p_value"] < 0.01
    assert result["reasons"]


def test_psi_grows_with_shift():
    rng, reference = samples()
    small = population_stability_index(reference, rng.normal(0.29, 0.06, 500))
    large = population_stability_index(reference, rng.normal(0.45, 0.06, 500))
    assert small < 0.1
    assert large > 0.2


def test_retrain_after_three_consecutive_alert_days():
    assert should_retrain([False, True, True, True])["retrain"] is True


def test_no_retrain_if_alert_days_are_not_consecutive():
    assert should_retrain([True, True, False, True])["retrain"] is False
    assert should_retrain([True, True])["retrain"] is False


def test_retrain_on_accuracy_drop_above_five_points():
    assert should_retrain([False], accuracy_drop=0.06)["retrain"] is True
    assert should_retrain([False], accuracy_drop=0.04)["retrain"] is False
    assert should_retrain([False], accuracy_drop=None)["retrain"] is False


def test_jsonl_roundtrip(tmp_path):
    path = tmp_path / "x.jsonl"
    append_jsonl(path, {"a": 1})
    append_jsonl(path, {"a": 2})
    assert read_jsonl(path) == [{"a": 1}, {"a": 2}]
