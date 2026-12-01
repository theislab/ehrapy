from __future__ import annotations

import ehrdata as ed
import numpy as np
import pandas as pd
import pytest
from ehrdata import EHRData

import ehrapy as ep


def test_stratified_table_one_returns_none_inplace(edata_mini):
    out = ep.tl.stratified_table_one(
        edata_mini,
        groupby="station",
        columns=["glucose", "weight", "disease"],
        nonnormal=["glucose"],
    )
    assert out is None
    assert "stratified_table_one" in edata_mini.uns
    assert isinstance(edata_mini.uns["stratified_table_one"]["table"], pd.DataFrame)


def test_stratified_table_one_stores_results(edata_mini):
    ep.tl.stratified_table_one(
        edata_mini,
        groupby="station",
        columns=["glucose", "weight", "disease"],
        nonnormal=["glucose"],
    )
    res = edata_mini.uns["stratified_table_one"]
    assert res["groupby"] == "station"
    assert set(res["groups"]) == {"ICU", "MICU"}
    assert set(res["categorical"]) == {"disease"}
    assert set(res["pvalues"].keys()) == {"glucose", "weight", "disease"}
    for v in res["pvalues"].values():
        assert v == "<0.001" or len(v.split(".")[-1]) == 3
    assert sum(res["group_counts"].values()) == edata_mini.n_obs


def test_stratified_table_one_custom_key(edata_mini):
    ep.tl.stratified_table_one(
        edata_mini,
        groupby="station",
        columns=["glucose", "disease"],
        key_added="my_table",
    )
    assert "my_table" in edata_mini.uns
    assert "stratified_table_one" not in edata_mini.uns


def test_stratified_table_one_copy(edata_mini):
    out = ep.tl.stratified_table_one(
        edata_mini,
        groupby="station",
        columns=["glucose", "disease"],
        copy=True,
    )
    assert isinstance(out, EHRData)
    assert "stratified_table_one" in out.uns
    assert "stratified_table_one" not in edata_mini.uns


def test_stratified_table_one_invalid_groupby(edata_mini):
    with pytest.raises(ValueError, match="not found in edata.obs"):
        ep.tl.stratified_table_one(edata_mini, groupby="does_not_exist")


def test_stratified_table_one_single_group(edata_mini):
    edata_mini.obs["constant"] = "x"
    with pytest.raises(ValueError, match="fewer than 2 unique"):
        ep.tl.stratified_table_one(edata_mini, groupby="constant", columns=["glucose"])


def test_stratified_table_one_invalid_columns(edata_mini):
    with pytest.raises(ValueError, match="not found in edata.obs"):
        ep.tl.stratified_table_one(edata_mini, groupby="station", columns=["glucose", "no_such_column"])


def test_stratified_table_one_requires_ehrdata():
    with pytest.raises(ValueError, match="must be an EHRData"):
        ep.tl.stratified_table_one(
            pd.DataFrame({"a": [1, 2], "g": ["x", "y"]}),  # type: ignore[arg-type]
            groupby="g",
        )


def test_stratified_table_one_three_groups(edata_mini):
    """Three-group comparison should use ANOVA / Kruskal-Wallis / chi-square."""
    ep.tl.stratified_table_one(
        edata_mini,
        groupby="disease",
        columns=["glucose", "weight", "station"],
        nonnormal=["glucose"],
    )
    res = edata_mini.uns["stratified_table_one"]
    assert set(res["groups"]) == {"A", "B", "C"}
    assert set(res["pvalues"].keys()) == {"glucose", "weight", "station"}


def test_stratified_table_one_writes_h5ad(edata_mini, tmp_path):
    ep.tl.stratified_table_one(edata_mini, groupby="station", columns=["glucose", "disease"])

    edata_mini.write_h5ad(tmp_path / "table_one.h5ad")
    table = ed.io.read_h5ad(tmp_path / "table_one.h5ad").uns["stratified_table_one"]["table"]

    pd.testing.assert_frame_equal(table, edata_mini.uns["stratified_table_one"]["table"], check_index_type=False)
    assert table.loc[table["variable"] == "disease, n (%)", "level"].tolist() == ["A", "B", "C"]


def test_stratified_table_one_stores_adjusted_pvalues(edata_mini):
    columns = ["glucose", "weight", "disease"]
    ep.tl.stratified_table_one(edata_mini, groupby="station", columns=columns, pval_adjust="bonferroni")

    res = edata_mini.uns["stratified_table_one"]
    table = res["table"]
    shown = {
        column: table.loc[table["variable"].str.startswith(f"{column}, "), "P-Value (adjusted)"].iloc[0]
        for column in columns
    }
    assert res["pvalues"] == shown == {"glucose": "0.072", "weight": "0.604", "disease": "1.000"}


def test_stratified_table_one_leaves_out_missing_groups(edata_mini):
    columns = ["glucose", "weight", "disease"]
    edata_mini.obs.loc[edata_mini.obs_names[[0, 6]], "station"] = np.nan
    complete = edata_mini[edata_mini.obs["station"].notna()].copy()

    ep.tl.stratified_table_one(edata_mini, groupby="station", columns=columns)
    ep.tl.stratified_table_one(complete, groupby="station", columns=columns)

    res = edata_mini.uns["stratified_table_one"]
    expected = complete.uns["stratified_table_one"]
    assert res["groups"] == expected["groups"] == ["ICU", "MICU"]
    assert res["group_counts"] == expected["group_counts"]
    assert res["pvalues"] == expected["pvalues"]
    assert "nan" not in res["table"].columns
