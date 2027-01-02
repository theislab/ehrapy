import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import ehrdata as ed
import matplotlib.collections as mcoll
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from ehrdata.core.constants import DEFAULT_TEM_LAYER_NAME, FEATURE_TYPE_KEY, NUMERIC_TAG
from testing.fast_array_utils import Flags

import ehrapy as ep

CURRENT_DIR = Path(__file__).parent
_TEST_IMAGE_PATH = f"{CURRENT_DIR}/_images"

# to avoid differences in outputs that occur because of CPU differences
os.environ["NUMBA_CPU_NAME"] = "generic"


def test_scatter_plot(mimic_2, check_same_image):
    edata_subset = mimic_2[:, ["age", "icu_los_day"]].copy()
    ax = ep.pl.scatter(edata_subset, x="age", y="icu_los_day", color="#fe57a1", show=False)
    fig = ax.figure

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/scatter_scanpy_plt",
    )
    plt.close("all")


def _require_scanpy_v2_preview():
    if not hasattr(sc.settings, "preset"):
        pytest.skip("Scanpy v2 preview requires Scanpy 1.13 or later.")

    missing = [name for name in ("hv_anndata", "illico") if find_spec(name) is None]
    if missing:
        pytest.skip(
            "Scanpy v2 preview requires optional dependencies "
            f"{', '.join(missing)}; install them with scanpy[scanpy2]."
        )


def test_import_ehrapy_with_scanpy_v2_preview_enabled():
    _require_scanpy_v2_preview()

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import scanpy as sc; sc.settings.preset = 'scanpy-v2-preview'; import ehrapy",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_scatter_plot_with_scanpy_v2_preview(mimic_2):
    _require_scanpy_v2_preview()

    previous_preset = sc.settings.preset
    try:
        sc.settings.preset = "scanpy-v2-preview"
        edata_subset = mimic_2[:, ["age", "icu_los_day"]].copy()
        ax = ep.pl.scatter(edata_subset, x="age", y="icu_los_day", color="#fe57a1", show=False)
        assert ax is not None
    finally:
        sc.settings.preset = previous_preset
        plt.close("all")


def test_scatter_plot_3D(edata_blob_small):
    expected = ep.pl.scatter(edata_blob_small, x="feature_1", y="feature_2", color="feature_3", show=False)

    ax = ep.pl.scatter(
        edata_blob_small, layers=DEFAULT_TEM_LAYER_NAME, x="feature_1", y="feature_2", color="feature_3", show=False
    )

    np.testing.assert_array_equal(ax.collections[0].get_offsets(), expected.collections[0].get_offsets())
    np.testing.assert_array_equal(ax.collections[0].get_array(), expected.collections[0].get_array())
    plt.close("all")


def test_heatmap_plot(edata_mini, check_same_image):
    ax_dict = ep.pl.heatmap(
        edata_mini,
        var_names=["idx", "sys_bp_entry", "dia_bp_entry", "glucose", "weight", "in_days"],
        groupby="station",
        show=False,
        figsize=(5, 6),
    )

    fig = ax_dict["heatmap_ax"].get_figure()

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/heatmap_scanpy_plt",
        tol=25,
    )
    plt.close("all")


def test_heatmap_plot_3D(edata_blob_small):
    ep.pl.heatmap(edata_blob_small, var_names=["feature_1", "feature_2"], groupby="cluster")
    with pytest.raises(ValueError, match=r"only supports 2D data"):
        ep.pl.heatmap(
            edata_blob_small, layer=DEFAULT_TEM_LAYER_NAME, var_names=["feature_1", "feature_2"], groupby="cluster"
        )


def test_dotplot_plot(mimic_2, check_same_image):
    edata = mimic_2[
        :,
        [
            "abg_count",
            "wbc_first",
            "hgb_first",
            "potassium_first",
            "tco2_first",
            "bun_first",
            "creatinine_first",
            "pco2_first",
            "service_unit",
        ],
    ].copy()

    edata.obs["service_unit"] = mimic_2[:, "service_unit"].X.toarray().ravel().astype(str)
    edata._inplace_subset_var([var for var in edata.var_names if var != "service_unit"])
    edata.X = edata.X.astype(float)

    ax = ep.pl.dotplot(
        edata,
        var_names=edata.var_names,
        groupby="service_unit",
        show=False,
        figsize=(5, 6),
    )

    ax["mainplot_ax"].get_figure()

    # ticks exist and are non empty
    xt = [t.get_text().strip() for t in ax["mainplot_ax"].get_xticklabels() if t.get_text().strip()]
    yt = [t.get_text().strip() for t in ax["mainplot_ax"].get_yticklabels() if t.get_text().strip()]

    for v in edata.var_names:
        assert v in xt

    for g in edata.obs["service_unit"].cat.categories:
        assert str(g) in yt

    # dot counts match expected
    n = 0
    for coll in ax["mainplot_ax"].collections:
        if isinstance(coll, mcoll.PathCollection):
            offsets = coll.get_offsets()
            if offsets is not None:
                n += len(offsets)

    n_groups = edata.obs["service_unit"].nunique()
    assert n == n_groups * len(edata.var_names)


def test_dotplot_plot_image(mimic_2, check_same_image):
    edata = mimic_2[
        :,
        [
            "abg_count",
            "wbc_first",
            "hgb_first",
            "potassium_first",
            "tco2_first",
            "bun_first",
            "creatinine_first",
            "pco2_first",
            "service_unit",
        ],
    ].copy()

    edata.obs["service_unit"] = mimic_2[:, "service_unit"].X.toarray().ravel().astype(str)
    edata._inplace_subset_var([var for var in edata.var_names if var != "service_unit"])
    edata.X = edata.X.astype(float)

    ax = ep.pl.dotplot(
        edata,
        var_names=edata.var_names,
        groupby="service_unit",
        show=False,
        figsize=(5, 6),
    )

    fig = ax["mainplot_ax"].get_figure()

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/dotplot_scanpy_plt",
        tol=25,
    )
    plt.close("all")


def test_dotplot_plot_3D(edata_blob_small):
    ep.pl.dotplot(edata_blob_small, var_names=["feature_1", "feature_2"], groupby="cluster")
    with pytest.raises(ValueError, match=r"only supports 2D data"):
        ep.pl.dotplot(
            edata_blob_small, layer=DEFAULT_TEM_LAYER_NAME, var_names=["feature_1", "feature_2"], groupby="cluster"
        )


def test_tracks_plot(mimic_2, check_same_image):
    edata_sample = mimic_2[
        :200, ["age", "gender_num", "weight_first", "bmi", "sapsi_first", "day_icu_intime_num", "hour_icu_intime"]
    ].copy()
    edata_sample.obs["service_unit"] = mimic_2[:200, "service_unit"].X.toarray().ravel().astype(str)
    edata_sample.obs["service_unit"] = edata_sample.obs["service_unit"].astype("category")
    edata_sample._inplace_subset_var([var for var in edata_sample.var_names if var != "service_unit"])
    edata_sample.X = edata_sample.X.astype(float)

    ax = ep.pl.tracksplot(
        edata_sample,
        var_names=["age", "gender_num", "weight_first", "bmi", "sapsi_first", "day_icu_intime_num", "hour_icu_intime"],
        groupby="service_unit",
        show=False,
    )
    fig = ax["groupby_ax"].figure
    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/tracksplot_scanpy_plt",
        tol=25,
    )
    plt.close("all")


def test_tracksplot_3D(edata_blob_small):
    edata_blob_small.obs["cluster"] = edata_blob_small.obs["cluster"].astype("category")
    ep.pl.tracksplot(edata_blob_small, var_names=["feature_1", "feature_2"], groupby="cluster")
    with pytest.raises(ValueError, match=r"only supports 2D data"):
        ep.pl.tracksplot(
            edata_blob_small, var_names=["feature_1", "feature_2"], groupby="cluster", layer=DEFAULT_TEM_LAYER_NAME
        )


def test_violin_plot(mimic_2, check_same_image):
    edata_sample = mimic_2[:200, ["age"]].copy()
    edata_sample.obs["service_unit"] = mimic_2[:200, "service_unit"].X.toarray().ravel().astype(str)
    edata_sample.obs["service_unit"] = edata_sample.obs["service_unit"].astype("category")

    ax = ep.pl.violin(edata_sample, keys="age", groupby="service_unit", show=False, jitter=False)
    fig = ax.get_figure()

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/violin_scanpy_plt",
    )
    plt.close("all")


def test_violin_plot_without_legend(mimic_2):
    edata_sample = mimic_2[:200, ["age"]].copy()
    edata_sample.obs["aline_flg"] = mimic_2[:200, "aline_flg"].X.toarray().ravel().astype(int)
    edata_sample.obs["aline_flg"] = edata_sample.obs["aline_flg"].astype("category")

    ax = ep.pl.violin(edata_sample, keys="age", groupby="aline_flg", show=False)

    assert ax.get_legend() is None
    plt.close("all")


def test_violin_plot_3D(edata_blob_small):
    ep.pl.violin(edata_blob_small, keys=["feature_1", "feature_2"], groupby="cluster")
    with pytest.raises(ValueError, match=r"only supports 2D data"):
        ep.pl.violin(edata_blob_small, keys=["feature_1", "feature_2"], groupby="cluster", layer=DEFAULT_TEM_LAYER_NAME)


def test_matrix_plot(mimic_2, check_same_image):
    edata_sample = mimic_2[
        :200,
        [
            "abg_count",
            "wbc_first",
            "hgb_first",
            "potassium_first",
            "tco2_first",
            "bun_first",
            "creatinine_first",
            "pco2_first",
        ],
    ].copy()
    edata_sample.obs["service_unit"] = mimic_2[:200, "service_unit"].X.toarray().ravel().astype(str)
    edata_sample.obs["service_unit"] = edata_sample.obs["service_unit"].astype("category")
    edata_sample.X = edata_sample.X.astype(float)

    ax = ep.pl.matrixplot(
        edata_sample,
        var_names=[
            "abg_count",
            "wbc_first",
            "hgb_first",
            "potassium_first",
            "tco2_first",
            "bun_first",
            "creatinine_first",
            "pco2_first",
        ],
        groupby="service_unit",
        show=False,
    )
    fig = ax["mainplot_ax"].figure

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/matrix_scanpy_plot",
        tol=25,
    )
    plt.close("all")


def test_matrix_plot_3D(edata_blob_small):
    ep.pl.matrixplot(edata_blob_small, var_names=["feature_1", "feature_2"], groupby="cluster")
    with pytest.raises(ValueError, match=r"only supports 2D data"):
        ep.pl.matrixplot(
            edata_blob_small, var_names=["feature_1", "feature_2"], groupby="cluster", layer=DEFAULT_TEM_LAYER_NAME
        )


def test_stacked_violin_plot(mimic_2, check_same_image):
    var_names = ["icu_los_day", "hospital_los_day", "age", "gender_num", "weight_first", "bmi"]

    edata_sample = mimic_2[:200, var_names].copy()
    edata_sample.obs["service_unit"] = mimic_2[:200, "service_unit"].X.toarray().ravel().astype(str)
    edata_sample.obs["service_unit"] = edata_sample.obs["service_unit"].astype("category")
    edata_sample.X = edata_sample.X.astype(float)

    ax = ep.pl.stacked_violin(
        edata_sample,
        var_names=["icu_los_day", "hospital_los_day", "age", "gender_num", "weight_first", "bmi"],
        groupby="service_unit",
        show=False,
    )
    fig = ax["mainplot_ax"].figure

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/stacked_violin_scanpy_plt",
        tol=25,
    )
    plt.close("all")


def test_stacked_violin_plot_3D(edata_blob_small):
    ep.pl.stacked_violin(edata_blob_small, var_names=["feature_1", "feature_2"], groupby="cluster")
    with pytest.raises(ValueError, match=r"only supports 2D data"):
        ep.pl.stacked_violin(
            edata_blob_small, var_names=["feature_1", "feature_2"], groupby="cluster", layer=DEFAULT_TEM_LAYER_NAME
        )


def test_clustermap(mimic_2_encoded, check_same_image):
    edata_sample = mimic_2_encoded[:200, ["abg_count", "wbc_first", "hgb_first"]].copy()

    mask = np.isfinite(edata_sample.X).all(axis=1)
    edata_clean = edata_sample[mask].copy()

    ax = ep.pl.clustermap(edata_clean, show=False)
    fig = ax.figure
    fig.set_dpi(80)

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/clustermap_scanpy",
    )
    plt.close("all")


@pytest.mark.parametrize(
    ("plotter"),
    [
        "rank_features_groups",
        "rank_features_groups_violin",
        "rank_features_groups_stacked_violin",
        "rank_features_groups_matrixplot",
        "rank_features_groups_tracksplot",
    ],
)
def test_rank_features_groups_plots(mimic_2_encoded, plotter):
    # in scanpy tests, there is no testing for rank_genes_groups plot but for tool function,
    # issue: https://github.com/scverse/scanpy/issues/3787
    # here I only test if these plotting functions produce a valid plot with correct properties e.g axes, labels
    edata = mimic_2_encoded[
        :200,
        [
            "abg_count",
            "wbc_first",
            "hgb_first",
            "potassium_first",
            "tco2_first",
            "bun_first",
            "creatinine_first",
            "pco2_first",
        ],
    ].copy()

    edata.obs["service_unit"] = pd.Categorical(
        edata.obs["service_unit"],
        categories=sorted(pd.unique(edata.obs["service_unit"])),
        ordered=True,
    )

    ep.tl.rank_features_groups(edata, groupby="service_unit")

    first_group = edata.obs["service_unit"].cat.categories[0]

    plot_fn = getattr(ep.pl, plotter)
    result = plot_fn(
        edata,
        key="rank_features_groups",
        groups=[first_group],
        show=False,
    )
    # to generate the result as list[Axes] regardless of return type
    axes = []
    if isinstance(result, dict):
        for v in result.values():
            if isinstance(v, list):
                for a in v:
                    if hasattr(a, "get_figure"):
                        axes.append(a)
            else:
                if hasattr(v, "get_figure"):
                    axes.append(v)
    elif isinstance(result, list):
        axes = result
    elif hasattr(result, "get_figure"):
        axes = [result]
    else:
        pytest.skip(f"unexpected return type from {plotter}: {type(result)}")

    assert axes
    ax = axes[0]
    assert hasattr(ax, "figure")

    labels = []
    for a in axes:
        labels.extend([t.get_text().strip() for t in a.get_xticklabels()])
        labels.extend([t.get_text().strip() for t in a.get_yticklabels()])
        if a.get_xlabel():
            labels.append(a.get_xlabel().strip())
        if a.get_ylabel():
            labels.append(a.get_ylabel().strip())
    assert any(labels)


@pytest.fixture
def edata_ranked(mimic_2_encoded):
    edata = mimic_2_encoded[:200, ["wbc_first", "hgb_first", "potassium_first", "tco2_first", "bun_first"]].copy()
    ep.tl.rank_features_groups(edata, groupby="service_unit")
    return edata


@pytest.mark.parametrize(
    "plotter",
    [
        "rank_features_groups",
        "rank_features_groups_violin",
        "rank_features_groups_stacked_violin",
        "rank_features_groups_heatmap",
        "rank_features_groups_dotplot",
        "rank_features_groups_matrixplot",
        "rank_features_groups_tracksplot",
    ],
)
def test_rank_features_groups_plots_default_key(edata_ranked, plotter):
    getattr(ep.pl, plotter)(edata_ranked, show=False)
    plt.close("all")


def test_rank_features_groups_dotplot_titles(edata_ranked):
    dp = ep.pl.rank_features_groups_dotplot(edata_ranked, return_fig=True)
    assert dp.color_legend_title == "Mean value in group"
    assert dp.size_title == "Fraction of observations\nin group (%)"

    dp = ep.pl.rank_features_groups_dotplot(edata_ranked, values_to_plot="logfoldchanges", return_fig=True)
    assert dp.color_legend_title == "log fold change"

    dp = ep.pl.rank_features_groups_dotplot(edata_ranked, colorbar_title="custom", return_fig=True)
    assert dp.color_legend_title == "custom"
    plt.close("all")


@pytest.mark.parametrize(
    "plotter", ["dotplot", "matrixplot", "stacked_violin", "violin", "umap", "rank_features_groups_matrixplot"]
)
def test_plots_read_X_not_raw(edata_blob_small, plotter):
    edata_blob_small.obs["group"] = pd.Categorical(["a", "b"] * (edata_blob_small.n_obs // 2))
    edata_blob_small.raw = edata_blob_small[:, :5]
    feature = edata_blob_small.var_names[-1]

    match plotter:
        case "violin":
            ep.pl.violin(edata_blob_small, keys=feature, groupby="group", show=False)
        case "umap":
            ep.tl.umap(edata_blob_small)
            ep.pl.umap(edata_blob_small, color=feature, show=False)
        case "rank_features_groups_matrixplot":
            ep.tl.rank_features_groups(edata_blob_small, groupby="group")
            ep.pl.rank_features_groups_matrixplot(edata_blob_small, n_features=edata_blob_small.n_vars, show=False)
        case _:
            getattr(ep.pl, plotter)(edata_blob_small, var_names=[feature], groupby="group", show=False)
    plt.close("all")


def test_rank_features_groups_heatmap(mimic_2_encoded, check_same_image):
    edata_sample = mimic_2_encoded[
        :200, ["wbc_first", "hgb_first", "potassium_first", "tco2_first", "bun_first", "pco2_first"]
    ].copy()

    ep.tl.rank_features_groups(edata_sample, groupby="service_unit")

    # To see the numerical results

    groups = edata_sample.uns["rank_features_groups"]["names"].dtype.names
    for group in groups:
        print(f"\nGroup: {group}")
        names = edata_sample.uns["rank_features_groups"]["names"][group]
        scores = edata_sample.uns["rank_features_groups"]["scores"][group]
        pvals = edata_sample.uns["rank_features_groups"]["pvals"][group]
        print("Top features:")
        for name, score, pval in zip(names, scores, pvals, strict=False):
            print(f"  {name}: score={score:.4f}, pval={pval:.4e}")

    ax = ep.pl.rank_features_groups_heatmap(edata_sample, key="rank_features_groups", show=False)

    fig = ax["heatmap_ax"].figure
    fig.set_size_inches(8, 6)
    fig.subplots_adjust(left=0.2, right=0.8, bottom=0.2, top=0.8)

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/rank_features_groups_heatmap_scanpy",
        tol=25,
    )
    plt.close("all")


from matplotlib.collections import PathCollection


def test_rank_features_groups_dotplot(mimic_2_encoded):
    edata_sample = mimic_2_encoded[
        :200, ["wbc_first", "hgb_first", "potassium_first", "tco2_first", "bun_first"]
    ].copy()
    ep.tl.rank_features_groups(edata_sample, groupby="service_unit")

    plot = ep.pl.rank_features_groups_dotplot(
        edata_sample, key="rank_features_groups", groupby="service_unit", show=False
    )

    ax = plot["mainplot_ax"]

    # ticks exist and are non-empty
    xt = [t.get_text().strip() for t in ax.get_xticklabels() if t.get_text().strip()]
    yt = [t.get_text().strip() for t in ax.get_yticklabels() if t.get_text().strip()]
    assert xt
    assert yt

    expected_groups = {str(g) for g in edata_sample.obs["service_unit"].cat.categories}
    assert set(yt) == expected_groups

    colls = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert colls

    sizes = [len(c.get_offsets()) for c in colls if c.get_offsets() is not None]
    assert sizes

    n_groups = edata_sample.obs["service_unit"].nunique()
    expected_points = n_groups * (n_groups * len(edata_sample.var_names))

    # Main dot layer should be the largest collection
    assert max(sizes) == expected_points

    plt.close("all")


def test_rank_features_groups_dotplot_image(mimic_2_encoded, check_same_image):
    edata_sample = mimic_2_encoded[
        :200, ["wbc_first", "hgb_first", "potassium_first", "tco2_first", "bun_first"]
    ].copy()
    ep.tl.rank_features_groups(edata_sample, groupby="service_unit")

    ax = ep.pl.rank_features_groups_dotplot(
        edata_sample, key="rank_features_groups", groupby="service_unit", show=False
    )

    fig = ax["mainplot_ax"].get_figure()
    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/rank_features_groups_dotplot_scanpy",
        tol=25,
    )
    plt.close("all")


def test_pca(mimic_2_sample_serv_unit_day_icu, check_same_image):
    edata = mimic_2_sample_serv_unit_day_icu.copy()
    edata = edata[~np.isnan(edata.X).any(axis=1)].copy()
    edata = edata[:200, :].copy()
    edata = ep.pp.encode(edata, autodetect=True)

    ep.pp.pca(edata)
    ep.pp.neighbors(edata)

    ax = ep.pl.pca(edata, color="service_unit", show=False)
    fig = ax.figure

    fig.set_size_inches(8, 6)
    fig.subplots_adjust(left=0.2, right=0.8, bottom=0.2, top=0.8)

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/pca",
    )
    plt.close("all")


def test_pca_loadings(mimic_2_sample_serv_unit_day_icu, check_same_image):
    edata = mimic_2_sample_serv_unit_day_icu.copy()
    edata = edata[~np.isnan(edata.X).any(axis=1)].copy()
    edata = edata[:200, :].copy()
    edata = ep.pp.encode(edata, autodetect=True)

    ep.pp.pca(edata)
    ep.pp.neighbors(edata)

    ep.pl.pca_loadings(edata, components="1,2,3", show=False)
    fig = plt.gcf()
    fig.set_size_inches(12, 6)
    fig.subplots_adjust(left=0.2, right=0.8, bottom=0.2, top=0.8)

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/pca_loadings",
        tol=40,
    )

    plt.close("all")


def test_pca_variance_ration(mimic_2_sample_serv_unit_day_icu, check_same_image):
    edata = mimic_2_sample_serv_unit_day_icu.copy()
    edata = edata[~np.isnan(edata.X).any(axis=1)].copy()
    edata = edata[:200, :].copy()
    edata = ep.pp.encode(edata, autodetect=True)

    ep.pp.pca(edata)
    ep.pp.neighbors(edata)

    ep.pl.pca_variance_ratio(edata, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 6)
    fig.subplots_adjust(left=0.2, right=0.8, bottom=0.2, top=0.8)

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/pca_variance_ratio",
        tol=25,
    )

    plt.close("all")


def test_pca_overview(mimic_2_sample_serv_unit_day_icu, check_same_image, clean_up_plots):
    edata = mimic_2_sample_serv_unit_day_icu.copy()
    edata = edata[~np.isnan(edata.X).any(axis=1)].copy()
    edata = edata[:200, :].copy()
    edata = ep.pp.encode(edata, autodetect=True)

    ep.pp.pca(edata)
    ep.pp.neighbors(edata)

    ep.pl.pca_overview(edata, components="1,2", color="service_unit", show=False)

    for id, fignum in enumerate(plt.get_fignums(), start=1):
        fig = plt.figure(fignum)
        if fignum == 2:
            fig.set_size_inches(12, 6)
        else:
            fig.set_size_inches(8, 6)
        fig.subplots_adjust(left=0.2, right=0.8, bottom=0.2, top=0.8)

        check_same_image(fig=fig, base_path=f"{_TEST_IMAGE_PATH}/pca_overview_{id}", tol=40)


def test_umap_functionality(mimic_2_sample_serv_unit_day_icu):
    edata = mimic_2_sample_serv_unit_day_icu.copy()
    edata = edata[~np.isnan(edata.X).any(axis=1)].copy()
    edata = edata[:200, :].copy()
    edata = ep.pp.encode(edata, autodetect=True)

    ep.pp.simple_impute(edata)
    ep.pp.log_norm(edata, offset=1)
    ep.pp.neighbors(edata, random_state=0)
    ep.tl.umap(edata, random_state=0)

    fig1 = ep.pl.umap(
        edata,
        color="day_icu_intime",
        frameon=False,
        vmax=["p99.0", None, None],
        vcenter=[0.015, None, None],
        show=False,
    )
    assert fig1 is not None

    fig2 = ep.pl.umap(
        edata,
        color=["day_icu_intime", "service_unit"],
        frameon=True,
        show=False,
    )
    assert fig2 is not None

    fig3 = ep.pl.umap(
        edata,
        color="day_icu_intime",
        frameon=False,
        cmap="viridis",
        show=False,
    )
    assert fig3 is not None

    plt.close("all")


"""
#issue: https://github.com/scverse/scanpy/issues/3787
def test_diffmap(mimic_2_sample_serv_unit_day_icu, check_same_image):
    edata = mimic_2_sample_serv_unit_day_icu.copy()
    edata = edata[~np.isnan(edata.X).any(axis=1)].copy()
    edata = edata[:200, :].copy()
    edata = ep.pp.encode(edata, autodetect=True)

    ep.pp.simple_impute(edata)
    ep.pp.log_norm(edata, offset=1)
    ep.pp.neighbors(edata)
    ep.tl.diffmap(edata)

    ep.pl.diffmap(edata, color="service_unit", show=False)
    fig = plt.gcf()

    fig.set_size_inches(16, 6)
    fig.subplots_adjust(left=0.2, right=0.8, bottom=0.2, top=0.8)

    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/diffmap",
        tol=2e-1,
    )
"""


def test_dpt_timeseries(mimic_2_encoded, check_same_image):
    edata = mimic_2_encoded.copy()

    ep.pp.knn_impute(
        edata, backend="scikit-learn", var_names=edata.var_names[edata.var[FEATURE_TYPE_KEY] == NUMERIC_TAG]
    )
    ep.pp.log_norm(edata, offset=1)
    ep.pp.pca(edata)
    ep.pp.neighbors(edata, method="gauss")
    ep.tl.leiden(edata, resolution=0.5, key_added="leiden_0_5")
    ep.tl.diffmap(edata, n_comps=10)

    edata.uns["iroot"] = np.flatnonzero(edata.obs["leiden_0_5"] == "0")[0]

    ep.tl.dpt(edata, n_branchings=2)
    ep.pl.dpt_timeseries(edata, show=False)

    fig = plt.gcf()
    check_same_image(
        fig=fig,
        base_path=f"{_TEST_IMAGE_PATH}/dpt_timeseries",
        tol=35,
    )


@pytest.fixture
def edata_embedded(rng) -> ed.EHRData:
    X = np.where(rng.random((40, 5)) < 0.3, 0, rng.gamma(2, size=(40, 5)))
    obs = pd.DataFrame({"group": pd.Categorical(np.repeat(["a", "b"], 20))}, index=[str(i) for i in range(40)])
    var = pd.DataFrame({FEATURE_TYPE_KEY: NUMERIC_TAG}, index=[f"feature_{i}" for i in range(5)])
    edata = ed.EHRData(X=X, obs=obs, var=var)
    ep.pp.pca(edata, n_comps=3)
    # dpt needs a graph with a branching, which the few observations of X don't have
    edata.obsm["X_pca"] = rng.standard_normal((40, 3))
    ep.pp.neighbors(edata, n_neighbors=5, use_rep="X_pca")
    ep.tl.umap(edata)
    ep.tl.paga(edata, groups="group")
    ep.tl.diffmap(edata, n_comps=3)
    edata.uns["iroot"] = 0
    ep.tl.dpt(edata, n_dcs=3, n_branchings=1)
    ep.tl.rank_features_groups(edata, "group")
    return edata


_VAR_NAMES = ["feature_0", "feature_1", "feature_2"]


@pytest.mark.array_type(skip=Flags.Disk | Flags.Gpu)
@pytest.mark.parametrize(
    ("plotter", "kwargs"),
    [
        ("dotplot", {"var_names": _VAR_NAMES, "groupby": "group", "return_fig": True}),
        ("matrixplot", {"var_names": _VAR_NAMES, "groupby": "group", "return_fig": True}),
        ("stacked_violin", {"var_names": _VAR_NAMES, "groupby": "group", "return_fig": True}),
        ("heatmap", {"var_names": _VAR_NAMES, "groupby": "group"}),
        ("tracksplot", {"var_names": _VAR_NAMES, "groupby": "group"}),
        ("violin", {"keys": _VAR_NAMES, "groupby": "group"}),
        ("clustermap", {"obs_keys": "group"}),
        ("scatter", {"x": "feature_0", "y": "feature_1", "color": "group"}),
        ("pca", {"color": "feature_0"}),
        ("umap", {"color": "feature_0"}),
        ("embedding", {"basis": "umap", "color": "feature_0"}),
        ("paga", {"color": "feature_0"}),
        ("paga_path", {"nodes": ["a", "b"], "keys": _VAR_NAMES}),
        ("dpt_timeseries", {}),
        ("rank_features_groups_violin", {"n_features": 2}),
        ("rank_features_groups_stacked_violin", {"n_features": 2}),
        ("rank_features_groups_heatmap", {"n_features": 2}),
        ("rank_features_groups_dotplot", {"n_features": 2}),
        ("rank_features_groups_matrixplot", {"n_features": 2}),
        ("rank_features_groups_tracksplot", {"n_features": 2}),
    ],
)
def test_scanpy_plots_array_types(array_type, plotter, kwargs, edata_embedded, clean_up_plots):
    plot = getattr(ep.pl, plotter)
    expected = plot(edata_embedded.copy(), show=False, **kwargs)
    X = edata_embedded.X = array_type(edata_embedded.X)

    result = plot(edata_embedded, show=False, **kwargs)

    assert edata_embedded.X is X
    if kwargs.get("return_fig"):
        pd.testing.assert_frame_equal(result.obs_tidy, expected.obs_tidy)


@pytest.mark.parametrize("plotter", ["pca", "umap", "diffmap", "embedding"])
def test_embedding_plots_3D(plotter, edata_embedded, clean_up_plots):
    kwargs = {"basis": "umap"} if plotter == "embedding" else {}
    edata_embedded.layers[DEFAULT_TEM_LAYER_NAME] = np.stack([edata_embedded.X] * 3, axis=2)
    edata_embedded.X = edata_embedded.layers[DEFAULT_TEM_LAYER_NAME]
    plot = getattr(ep.pl, plotter)

    plot(edata_embedded, color="group", show=False, **kwargs)
    with pytest.raises(ValueError, match="only supports 2D data"):
        plot(edata_embedded, color=["group", "feature_0"], show=False, **kwargs)


def test_violin_obs_3D(edata_blobs_3d, clean_up_plots):
    ep.pl.violin(edata_blobs_3d, keys="age", show=False)
    with pytest.raises(ValueError, match="only supports 2D data"):
        ep.pl.violin(edata_blobs_3d, keys=["age", "feature_0"], show=False)


def test_scatter_obs_3D(edata_blobs_3d, clean_up_plots):
    ax = ep.pl.scatter(edata_blobs_3d, x="age", y="feature_0", color="feature_1", show=False)

    points = np.column_stack([edata_blobs_3d.obs["age"], edata_blobs_3d.X[:, 0, 0]])
    np.testing.assert_array_equal(np.sort(ax.collections[0].get_offsets(), axis=0), np.sort(points, axis=0))


def test_dendrogram_3D(edata_blobs_3d, clean_up_plots):
    with pytest.raises(ValueError, match="only supports 2D data"):
        ep.pl.dendrogram(edata_blobs_3d, groupby="cluster", show=False)

    edata_blobs_3d.obsm["X_mean"] = edata_blobs_3d.X.mean(axis=2)
    ep.tl.dendrogram(edata_blobs_3d, groupby="cluster", use_rep="X_mean")
    ep.pl.dendrogram(edata_blobs_3d, groupby="cluster", show=False)
