import pytest

from churn import data


def test_clean_converts_total_charges_and_target(raw_frame):
    out = data.clean(raw_frame)

    assert out["TotalCharges"].dtype.kind == "f"
    assert out["TotalCharges"].isna().sum() == (raw_frame["tenure"] == 0).sum()
    assert set(out["Churn"].unique()) <= {0, 1}
    assert "customerID" not in out.columns
    assert len(out) == len(raw_frame)


def test_clean_does_not_mutate_input(raw_frame):
    before = raw_frame.copy()
    data.clean(raw_frame)
    assert raw_frame.equals(before)


def test_clean_rejects_missing_columns(raw_frame):
    with pytest.raises(ValueError, match="Missing required columns"):
        data.clean(raw_frame.drop(columns=["Contract"]))


def test_clean_rejects_unexpected_target_values(raw_frame):
    bad = raw_frame.copy()
    bad.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Churn"):
        data.clean(bad)
