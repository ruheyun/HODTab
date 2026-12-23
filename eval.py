import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
from pprint import pprint
from sdmetrics.reports.single_table import QualityReport
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics import explained_variance_score, mean_squared_error, mean_absolute_error, r2_score


def tstr(syn_df, val_df, test_df, target_col, task=None):
    X_train, y_train = syn_df.drop(columns=[target_col]), syn_df[target_col]
    X_val, y_val = val_df.drop(columns=[target_col]), val_df[target_col]
    X_test, y_test = test_df.drop(columns=[target_col]), test_df[target_col]

    if task not in ("binary", "multiclass", "regression"):
        raise ValueError("task is error")

    if task == 'binary':
        params = dict(
            objective="binary:logistic",
            eval_metric="logloss",
        )
        ModelCls = XGBClassifier
    elif task == 'multiclass':
        params = dict(
            objective="multi:softprob",
            num_class=max(y_train.nunique(), y_val.nunique(), y_test.nunique()),
            eval_metric="mlogloss",
        )
        ModelCls = XGBClassifier
    else:
        params = dict(
            objective="reg:squarederror",
            eval_metric="rmse",
        )
        ModelCls = XGBRegressor

    params.setdefault("n_estimators", 200)
    params.setdefault("max_depth", 10)
    params.setdefault("learning_rate", 0.1)
    params.setdefault("subsample", 0.9)
    params.setdefault("colsample_bytree", 0.9)
    params.setdefault("early_stopping_rounds", 50)
    params.setdefault("random_state", 42)

    model  = ModelCls(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    metrics = {}
    if task == "binary":
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        metrics["accuracy"] = accuracy_score(y_test, preds)
        metrics["f1"] = f1_score(y_test, preds, average="weighted")
        try:
            metrics["auc"] = roc_auc_score(y_test, probs)
        except ValueError:
            metrics["auc"] = None            # y 非 0/1 编码时跳过
    elif task == "multiclass":
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)
        metrics["accuracy"] = accuracy_score(y_test, preds)
        metrics["f1_macro"] = f1_score(y_test, preds, average="macro")
        try:
            metrics["auc_ovr_macro"] = roc_auc_score(
                y_test, probs, multi_class="ovr", average="macro"
            )
        except ValueError:
            metrics["auc_ovr_macro"] = None  # y 非 0..n-1 编码时跳过
    else:
        preds = model.predict(X_test)
        metrics["rmse"] = float(np.sqrt(mean_squared_error(y_test, preds)))
        metrics["mae"] = mean_absolute_error(y_test, preds)
        metrics["r2"] = r2_score(y_test, preds)

    return dict(
        task=task,
        metrics=metrics,
        best_iteration=getattr(model, "best_iteration", None),
        best_score=getattr(model, "best_score", None),
        # history=model.evals_result(),
    )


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
    