"""Unit tests for dataset ingestion, temporal splitting, and feature engineering pipelines."""

import numpy as np
import pandas as pd
import pytest

from conftest import write_csvs
from fraud.data.dataset import (
    assign_group,
    build_interim,
    column_audit,
    describe_splits,
    downcast,
    load_raw,
    make_splits,
    merge_tables,
    time_split,
    validate_merged,
)
from fraud.features.engineering import (
    blank_pattern_groups,
    constant_columns,
    device_family,
    make_amount_features,
    make_email_device_features,
    make_entity_features,
    make_missingness_features,
    make_time_features,
    provider_group,
    select_representatives,
    v_columns,
)
from fraud.features.pipeline import (
    FeatureSpec,
    FrequencyEncoder,
    build_feature_frame,
    log_clip,
    make_linear_preprocessor,
    make_tree_preprocessor,
)


# =====================================================================
# Data Ingestion & Splitting Tests
# =====================================================================

def test_downcast_shrinks_numeric_types():
    df = pd.DataFrame(
        {"a": np.array([1.5, 2.5], dtype="float64"), "b": np.array([1, 2], dtype="int64")}
    )
    out = downcast(df)
    assert out["a"].dtype == "float32"
    assert out["b"].dtype.itemsize < 8


def test_merge_is_a_left_join_and_keeps_every_transaction(raw_tables):
    trans, ident = raw_tables
    df = merge_tables(trans, ident)
    assert len(df) == len(trans)
    assert df["id_01"].notna().sum() == len(ident)


def test_merge_sorts_by_time_and_makes_text_categorical(merged):
    assert merged["TransactionDT"].is_monotonic_increasing
    assert isinstance(merged["ProductCD"].dtype, pd.CategoricalDtype)
    assert isinstance(merged["DeviceType"].dtype, pd.CategoricalDtype)


def test_validate_returns_summary_for_good_data(merged):
    summary = validate_merged(merged)
    assert summary["rows"] == len(merged)
    assert 0 < summary["fraud_rate_pct"] < 100
    assert 15 < summary["identity_coverage_pct"] < 35


@pytest.mark.parametrize(
    "column, value",
    [("TransactionID", None), ("isFraud", 2), ("TransactionAmt", 0.0)],
)
def test_validate_rejects_bad_data(merged, column, value):
    bad = merged.copy()
    bad.loc[1, column] = bad.loc[0, "TransactionID"] if column == "TransactionID" else value
    with pytest.raises(AssertionError):
        validate_merged(bad)


def test_column_audit_assigns_every_column(merged):
    audit = column_audit(merged)
    assert (audit["group"] != "UNASSIGNED").all()
    assert assign_group("V17") == "V_vesta"
    assert assign_group("id_05") == "identity_id"


def test_csv_round_trip_and_parquet_cache(tmp_path):
    raw = write_csvs(tmp_path / "raw", n=800, n_v=30)
    trans, ident = load_raw(raw)
    assert len(trans) == 800 and len(ident) > 0

    first = build_interim(raw_dir=raw, interim_dir=tmp_path / "interim")
    assert (tmp_path / "interim" / "merged.parquet").exists()
    second = build_interim(raw_dir=raw, interim_dir=tmp_path / "interim")
    assert len(first) == len(second) == 800


def test_load_raw_gives_a_clear_error_for_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path)


def test_split_is_strictly_time_ordered():
    df = pd.DataFrame({"TransactionDT": range(1000)}).sample(frac=1, random_state=0)
    labels = time_split(df)
    t = df["TransactionDT"]
    assert t[labels == "train"].max() < t[labels == "valid"].min()
    assert t[labels == "valid"].max() < t[labels == "test"].min()


def test_split_proportions():
    df = pd.DataFrame({"TransactionDT": range(1000)})
    shares = time_split(df).value_counts(normalize=True)
    assert abs(shares["train"] - 0.70) < 0.01
    assert abs(shares["valid"] - 0.15) < 0.01


def test_make_splits_covers_every_row_once(merged):
    splits = make_splits(merged)
    assert sum(len(part) for part in splits.values()) == len(merged)
    assert splits["train"]["TransactionDT"].max() < splits["valid"]["TransactionDT"].min()


def test_describe_splits_reports_fraud_counts(merged):
    table = describe_splits(make_splits(merged))
    assert list(table.index) == ["train", "valid", "test"]
    assert table["fraud_cases"].sum() == merged["isFraud"].sum()


# =====================================================================
# Feature Engineering & Preprocessor Tests
# =====================================================================

def test_amount_features():
    df = pd.DataFrame({"TransactionAmt": [10.0, 12.34, 0.5]})
    out = make_amount_features(df)
    assert list(out["amt_is_whole"]) == [1, 0, 0]
    assert list(out["amt_cents"]) == [0, 34, 50]
    assert np.allclose(out["log_amount"], np.log1p([10.0, 12.34, 0.5]))


def test_time_features():
    df = pd.DataFrame({"TransactionDT": [0, 3600 * 5, 86400 * 2 + 3600 * 14]})
    out = make_time_features(df)
    assert list(out["hour_of_day"]) == [0, 5, 14]
    assert list(out["day_of_week"]) == [0, 0, 2]


def test_provider_group_matching_and_wildcards():
    mapping = {
        "google": ["gmail.com"],
        "microsoft": ["hotmail.*", "outlook.*"],
    }
    domains = pd.Series(["gmail.com", "HOTMAIL.FR", "outlook.com", "other.org", None])
    assert list(provider_group(domains, mapping)) == [
        "google",
        "microsoft",
        "microsoft",
        "other",
        "missing",
    ]


def test_device_family_first_matching_rule_wins():
    rules = [
        {"family": "samsung", "startswith": ["sm-"], "contains": []},
        {"family": "apple", "startswith": ["ios device"], "contains": []},
    ]
    info = pd.Series(["SM-G960F Build/R16", "iOS Device", "UnknownDevice", None])
    assert list(device_family(info, rules)) == ["samsung", "apple", "other", "missing"]


def test_email_device_features(merged):
    out = make_email_device_features(merged)
    assert set(out["email_match"].unique()) <= {0, 1}
    assert (out["r_email_missing"] == merged["R_emaildomain"].isna().astype(int)).all()
    assert "samsung" in set(out["device_family"])


def _entity_frame():
    return pd.DataFrame(
        {
            "card1": [1, 2, 1, 1, 2],
            "card2": [10, 20, 10, 10, 20],
            "card3": [150, 150, 150, 150, 150],
            "card5": [226, 226, 226, 226, 226],
            "addr1": [5, 6, 5, 5, 6],
            "TransactionDT": [100, 200, 300, 400, 500],
            "TransactionAmt": [10.0, 50.0, 30.0, 60.0, 70.0],
        }
    )


def test_entity_features_hand_calculated():
    out = make_entity_features(_entity_frame())
    assert list(out["prior_count"]) == [0, 0, 1, 2, 1]
    assert np.isnan(out.loc[0, "seconds_since_prev"]) and out.loc[2, "seconds_since_prev"] == 200
    assert out.loc[2, "prior_mean_amount"] == 10.0
    assert out.loc[3, "prior_mean_amount"] == 20.0
    assert out.loc[3, "amount_vs_prior_mean"] == 3.0


def test_entity_features_never_use_the_future():
    frame = _entity_frame()
    early = make_entity_features(frame.iloc[:3])
    full = make_entity_features(frame).iloc[:3]
    pd.testing.assert_frame_equal(early, full)


def test_entity_features_do_not_depend_on_row_order():
    frame = _entity_frame()
    shuffled = frame.sample(frac=1, random_state=1)
    expected = make_entity_features(frame)
    got = make_entity_features(shuffled).sort_index()
    pd.testing.assert_frame_equal(expected, got)


def test_frequency_encoder_learns_shares_and_gives_zero_to_unseen():
    enc = FrequencyEncoder().fit(pd.DataFrame({"a": ["x", "x", "y", "z"]}))
    out = enc.transform(pd.DataFrame({"a": ["x", "y", "never"]}))
    assert list(out["a"]) == [0.5, 0.25, 0.0]


def test_log_clip_handles_negatives():
    assert log_clip(np.array([-5.0, 0.0, np.e - 1]))[2] == pytest.approx(1.0)
    assert log_clip(np.array([-5.0]))[0] == 0.0


def test_v_groups_and_representative_selection(merged):
    cols = v_columns(merged)
    groups = blank_pattern_groups(merged, cols)
    assert 1 < len(groups) <= len(cols)
    assert sorted(c for g in groups.values() for c in g) == sorted(cols)

    selected = select_representatives(merged, groups, sample_rows=4000)
    assert 0 < len(selected) <= len(groups)
    assert set(selected) <= set(cols)


def test_constant_columns_found():
    df = pd.DataFrame({"a": [1, 1, 1], "b": [1, 2, 3], "c": [np.nan] * 3})
    assert set(constant_columns(df, ["a", "b", "c"])) == {"a", "c"}


@pytest.fixture(scope="module")
def feature_setup(merged):
    spec = FeatureSpec.build(["V1", "V30"])
    return spec, build_feature_frame(merged, spec)


def test_feature_frame_has_all_required_columns(feature_setup):
    spec, frame = feature_setup
    needed = (
        spec.numeric + spec.codes + spec.all_categorical + spec.engineered_numeric + spec.frequency
    )
    assert set(needed) <= set(frame.columns)
    assert len(frame) == 4000


def test_spec_groups_can_be_switched_off(feature_setup):
    spec, _ = feature_setup
    assert "hour_of_day" in spec.engineered_numeric
    assert "hour_of_day" not in spec.without("time").engineered_numeric
    assert spec.base_only().engineered_numeric == []
    with pytest.raises(ValueError):
        spec.without("not_a_group")


@pytest.mark.parametrize("maker", [make_tree_preprocessor, make_linear_preprocessor])
def test_preprocessors_fit_and_transform(feature_setup, maker):
    spec, frame = feature_setup
    prep = maker(spec)
    train, other = frame.iloc[:2800], frame.iloc[2800:]
    out_train = prep.fit_transform(train)
    out_other = prep.transform(other)
    assert out_train.shape[0] == 2800 and out_other.shape[0] == 1200
    assert list(out_train.columns) == list(out_other.columns)
    assert len(prep.get_feature_names_out()) == out_train.shape[1]
    if maker is make_linear_preprocessor:
        assert not out_train.isna().any().any()
