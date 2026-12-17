import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
from pprint import pprint
from sdmetrics.reports.single_table import QualityReport


# Wasserstein Distance
def compute_wd_numerical(real_df, syn_df, numerical_cols, normalize=True):
    wds = {}
    for col in numerical_cols:
        x = real_df[col].dropna().astype(float).values
        y = syn_df[col].dropna().astype(float).values
        if normalize:
            lo = min(x.min(), y.min())
            hi = max(x.max(), y.max())
            rng = hi - lo if hi > lo else 1.0
            x = (x - lo) / rng
            y = (y - lo) / rng
        wds[col] = wasserstein_distance(x, y)
    return wds


# Jensen–Shannon Divergence
def compute_jsd_categorical(real_df, syn_df, categorical_cols):
    jsds = {}
    for col in categorical_cols:
        cats = sorted(set(real_df[col].dropna().unique())
                      | set(syn_df[col].dropna().unique()))

        p = real_df[col].value_counts(normalize=True).reindex(cats, fill_value=0).values
        q = syn_df[col].value_counts(normalize=True).reindex(cats, fill_value=0).values

        jsd = jensenshannon(p, q, base=2) ** 2

        jsds[col] = jsd
    return jsds


def evaluate(real_df, syn_df, numerical_cols, categorical_cols,
             normalize_wd=True):
    wd_per_col = compute_wd_numerical(real_df, syn_df, numerical_cols,
                                      normalize=normalize_wd)
    jsd_per_col = compute_jsd_categorical(real_df, syn_df, categorical_cols)

    wd_mean = float(np.mean(list(wd_per_col.values()))) if wd_per_col else float("nan")
    jsd_mean = float(np.mean(list(jsd_per_col.values()))) if jsd_per_col else float("nan")

    return {
        "WD_per_column": wd_per_col,
        "JSD_per_column": jsd_per_col,
        "WD_mean": wd_mean,       # 越小越好，0 表示完全一致
        "JSD_mean": jsd_mean,     # 越小越好，范围 [0, 1] (base=2)
    }


def build_metadata(df: pd.DataFrame) -> dict:
    columns = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            columns[col] = {"sdtype": "numerical"}
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            columns[col] = {"sdtype": "datetime"}
        else:
            columns[col] = {"sdtype": "categorical"}
    return {"columns": columns}


def column_shape(real_df, syn_df, metadata=None):
    if metadata is None:
        metadata = build_metadata(real_df)

    report = QualityReport()
    report.generate(real_df, syn_df, metadata=metadata, verbose=False)

    properties = report.get_properties()

    return {
        row['Property']: (
            None if pd.isna(row['Score'])
            else float(row['Score'])
        )
        for _, row in properties.iterrows()
    }


if __name__ == "__main__":
    np.random.seed(0)
    n = 1000

    real_df = pd.DataFrame({
        "age":     np.random.normal(40, 10, n),
        "income":  np.random.lognormal(10, 0.5, n),
        "city":    np.random.choice(["BJ", "SH", "GZ", "SZ"], n, p=[.3, .3, .2, .2]),
        "gender":  np.random.choice(["M", "F"], n, p=[.55, .45]),
    })

    syn_df = pd.DataFrame({
        "age":     np.random.normal(42, 11, n),
        "income":  np.random.lognormal(10.1, 0.55, n),
        "city":    np.random.choice(["BJ", "SH", "GZ", "SZ"], n, p=[.25, .30, .25, .20]),
        "gender":  np.random.choice(["M", "F"], n, p=[.5, .5]),
    })

    num_cols = ["age", "income"]
    cat_cols = ["city", "gender"]

    # result = evaluate(real_df, syn_df, num_cols, cat_cols)
    result = column_shape(real_df, syn_df)
    pprint(result)
    