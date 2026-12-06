"""PredictIQ core: profiling, preprocessing, EDA, model training/comparison,
feature importance and prediction.

Everything here is plain pandas / scikit-learn so the whole workflow can be
explained (and tested) without the web layer.
"""
from __future__ import annotations

import io
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42
MAX_TRAIN_ROWS = 50_000
MIN_ROWS = 10
MAX_CLASSES = 30
MAX_CATEGORIES = 50
NA_VALUES = ["", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null", "None", "none",
             "?", "--", "-", "Missing", "missing", "MISSING"]


class PredictIQError(ValueError):
    """A problem the user can fix (bad file, bad option, ...)."""


# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #
CLASSIFIERS = {
    "logistic_regression": ("Logistic Regression", "Estimates class probabilities with a linear boundary.",
                            lambda: LogisticRegression(max_iter=2000)),
    "decision_tree": ("Decision Tree", "Predicts through a sequence of decision rules.",
                      lambda: DecisionTreeClassifier(max_depth=8, random_state=SEED)),
    "random_forest": ("Random Forest", "Combines many decision trees and votes.",
                      lambda: RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1)),
    "gradient_boosting": ("Gradient Boosting", "Builds trees one after another, each fixing the last one's errors.",
                          lambda: GradientBoostingClassifier(random_state=SEED)),
    "knn": ("K-Nearest Neighbours", "Predicts from the most similar records.",
            lambda: KNeighborsClassifier()),
}
REGRESSORS = {
    "linear_regression": ("Linear Regression", "Fits a straight-line relationship to predict a number.",
                          lambda: LinearRegression()),
    "decision_tree": ("Decision Tree", "Predicts through a sequence of decision rules.",
                      lambda: DecisionTreeRegressor(max_depth=8, random_state=SEED)),
    "random_forest": ("Random Forest", "Averages many decision trees.",
                      lambda: RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1)),
    "gradient_boosting": ("Gradient Boosting", "Builds trees one after another, each fixing the last one's errors.",
                          lambda: GradientBoostingRegressor(random_state=SEED)),
    "knn": ("K-Nearest Neighbours", "Predicts from the most similar records.",
            lambda: KNeighborsRegressor()),
}


def registry(task: str) -> dict:
    return CLASSIFIERS if task == "classification" else REGRESSORS


def available_models(task: str) -> list[dict]:
    return [{"key": k, "name": v[0], "description": v[1]} for k, v in registry(task).items()]


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
@dataclass
class Session:
    id: str
    filename: str
    raw: pd.DataFrame
    clean: pd.DataFrame | None = None
    cfg: dict = field(default_factory=dict)
    target: str | None = None
    task: str | None = None
    features: list[str] = field(default_factory=list)
    num_cols: list[str] = field(default_factory=list)
    cat_cols: list[str] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
    trained: dict | None = None
    importance_cache: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def jsonable(o: Any) -> Any:
    """Recursively convert numpy/pandas values into JSON-safe python values."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if o is pd.NA or o is pd.NaT:
        return None
    return o


def _is_num(s: pd.Series) -> bool:
    return is_numeric_dtype(s) and not is_bool_dtype(s)


def _r(x: float | None, d: int = 4):
    if x is None:
        return None
    x = float(x)
    return None if (math.isnan(x) or math.isinf(x)) else round(x, d)


def _to_str_nan(s: pd.Series) -> pd.Series:
    return s.map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)


def _label_series(s: pd.Series) -> pd.Series:
    """String class labels; integer-valued floats become '1' rather than '1.0'."""
    if _is_num(s) and (s.dropna() % 1 == 0).all():
        return s.astype("Int64").astype(str)
    return s.astype(str)


def _show(v: Any) -> Any:
    if pd.isna(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return _r(v, 4)
    return str(v) if not isinstance(v, (int, bool)) else v


def preview_rows(df: pd.DataFrame, n: int = 10) -> dict:
    head = df.head(n)
    return {"columns": list(map(str, head.columns)),
            "rows": [[_show(v) for v in row] for row in head.itertuples(index=False, name=None)]}


# --------------------------------------------------------------------------- #
# 1. Upload / profiling
# --------------------------------------------------------------------------- #
def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    if not raw or not raw.strip():
        raise PredictIQError("The file is empty.")
    df = None
    err: Exception | None = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc, na_values=NA_VALUES, keep_default_na=True)
            if df.shape[1] == 1:  # maybe a ; or tab separated file
                try:
                    alt = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python",
                                      na_values=NA_VALUES)
                    if alt.shape[1] > 1:
                        df = alt
                except Exception:
                    pass
            break
        except UnicodeDecodeError as e:
            err = e
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
            raise PredictIQError(f"Could not parse the file as CSV: {e}") from e
    if df is None:
        raise PredictIQError(f"Could not decode the file: {err}")

    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise PredictIQError("Column names must be unique.")
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    for c in df.columns:  # trim stray whitespace in text columns
        if not _is_num(df[c]) and not is_bool_dtype(df[c]):
            try:
                t = df[c].astype("string").str.strip()
                df[c] = t.where(t != "", other=pd.NA).astype(object)
            except Exception:
                pass
    if df.shape[1] < 2:
        raise PredictIQError("The dataset needs at least two columns (features and a target).")
    if len(df) < MIN_ROWS:
        raise PredictIQError(f"The dataset needs at least {MIN_ROWS} rows (found {len(df)}).")
    return df


def profile(df: pd.DataFrame) -> dict:
    cols = []
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        sample = [str(v) for v in s.dropna().head(3).tolist()]
        cols.append({
            "name": c, "dtype": str(s.dtype), "kind": "numeric" if _is_num(s) else "categorical",
            "missing": miss, "missing_pct": _r(100 * miss / len(df), 1),
            "unique": int(s.nunique(dropna=True)), "sample": sample,
        })
    n_missing = int(df.isna().sum().sum())
    return {
        "rows": len(df), "columns": df.shape[1],
        "numeric": sum(c["kind"] == "numeric" for c in cols),
        "categorical": sum(c["kind"] == "categorical" for c in cols),
        "missing_cells": n_missing,
        "missing_pct": _r(100 * n_missing / df.size, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_info": cols,
        "suggested_target": _suggest_target(df),
        "preview": preview_rows(df),
    }


def _suggest_target(df: pd.DataFrame) -> str:
    hints = ("target", "label", "class", "outcome", "purchase", "churn", "selected", "survived",
             "default", "price", "sales", "result", "status")
    for c in reversed(list(df.columns)):
        if any(h in c.lower() for h in hints):
            return c
    return df.columns[-1]


# --------------------------------------------------------------------------- #
# 2. Preprocessing
# --------------------------------------------------------------------------- #
def detect_task(y: pd.Series) -> str:
    y = y.dropna()
    if not _is_num(y):
        return "classification"
    n = y.nunique()
    if n <= 2:
        return "classification"
    if (y % 1 == 0).all() and n <= 10:
        return "classification"
    return "regression"


def preprocess(s: Session, cfg: dict) -> dict:
    target = cfg["target"]
    df = s.raw
    if target not in df.columns:
        raise PredictIQError(f"Target column '{target}' not found.")
    work = df.copy()
    steps: list[dict] = []
    dropped: list[dict] = []
    n0 = len(work)

    # --- columns the user dropped ------------------------------------------------
    user_drop = [c for c in cfg.get("drop_columns", []) if c in work.columns and c != target]
    for c in user_drop:
        dropped.append({"column": c, "reason": "dropped by you"})
    work = work.drop(columns=user_drop)

    # --- automatic column drops --------------------------------------------------
    for c in [c for c in work.columns if c != target]:
        s_ = work[c]
        n_unique = s_.nunique(dropna=True)
        name_is_id = re.search(r"(^|[_\s-])id$|^id($|[_\s-])|identifier|uuid", c.lower()) is not None
        reason = None
        if n_unique <= 1:
            reason = "constant column (no information)"
        elif not _is_num(s_) and n_unique > 0.9 * len(s_) and n_unique > 20:
            reason = "looks like an identifier (almost every value is unique)"
        elif _is_num(s_) and name_is_id and n_unique >= 0.95 * len(s_):
            reason = "looks like an identifier"
        elif not _is_num(s_) and n_unique > MAX_CATEGORIES:
            reason = f"too many distinct categories ({n_unique})"
        if reason:
            dropped.append({"column": c, "reason": reason})
            work = work.drop(columns=[c])
    if dropped:
        steps.append({"title": "Removed unusable columns",
                      "detail": "; ".join(f"{d['column']} ({d['reason']})" for d in dropped)})
    if work.shape[1] < 2:
        raise PredictIQError("No usable feature columns remain after cleaning.")

    # --- duplicates --------------------------------------------------------------
    removed_dups = 0
    if cfg.get("drop_duplicates", True):
        before = len(work)
        work = work.drop_duplicates()
        removed_dups = before - len(work)
    steps.append({"title": "Duplicate records",
                  "detail": f"Removed {removed_dups} duplicate row(s)." if cfg.get("drop_duplicates", True)
                  else "Kept (duplicate removal switched off)."})

    # --- missing target ----------------------------------------------------------
    before = len(work)
    work = work[work[target].notna()]
    miss_target = before - len(work)
    if miss_target:
        steps.append({"title": "Missing target values",
                      "detail": f"Removed {miss_target} row(s) with no value in '{target}' - they cannot be learned from."})

    features = [c for c in work.columns if c != target]
    num_cols = [c for c in features if _is_num(work[c])]
    cat_cols = [c for c in features if c not in num_cols]
    for c in cat_cols:
        work[c] = _to_str_nan(work[c])

    # --- outliers ----------------------------------------------------------------
    clipped = 0
    if cfg.get("outliers") == "clip":
        for c in num_cols:
            q1, q3 = work[c].quantile(0.25), work[c].quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            clipped += int(((work[c] < lo) | (work[c] > hi)).sum())
            work[c] = work[c].clip(lo, hi)
        steps.append({"title": "Outliers", "detail": f"Clipped {clipped} extreme value(s) to the IQR fences (1.5 x IQR)."})

    # --- missing feature values --------------------------------------------------
    missing_before = int(work[features].isna().sum().sum())
    num_strategy = cfg.get("numeric_missing", "median")
    cat_strategy = cfg.get("categorical_missing", "most_frequent")
    drop_subset = []
    if num_strategy == "drop":
        drop_subset += num_cols
    if cat_strategy == "drop":
        drop_subset += cat_cols
    rows_dropped_missing = 0
    if drop_subset:
        before = len(work)
        work = work.dropna(subset=drop_subset)
        rows_dropped_missing = before - len(work)
    remaining = int(work[features].isna().sum().sum())
    parts = []
    if rows_dropped_missing:
        parts.append(f"dropped {rows_dropped_missing} row(s) with missing values")
    if remaining:
        n_num = int(work[num_cols].isna().sum().sum()) if num_cols else 0
        n_cat = int(work[cat_cols].isna().sum().sum()) if cat_cols else 0
        if n_num:
            parts.append(f"{n_num} numeric gap(s) will be filled with the {num_strategy} (learned from training data only)")
        if n_cat:
            parts.append(f"{n_cat} categorical gap(s) will be filled with the most frequent value")
    steps.append({"title": "Missing values",
                  "detail": (f"Found {missing_before} missing cell(s): " + "; ".join(parts) + ".") if missing_before
                  else "No missing values found."})

    # --- task --------------------------------------------------------------------
    task = cfg.get("task", "auto")
    if task == "auto":
        task = detect_task(work[target])
    if task == "regression" and not _is_num(work[target]):
        raise PredictIQError(f"'{target}' is not numeric, so it can only be used for classification.")
    if task == "classification":
        n_classes = work[target].nunique()
        if n_classes < 2:
            raise PredictIQError(f"Target '{target}' has only one distinct value - nothing to predict.")
        if n_classes > MAX_CLASSES:
            raise PredictIQError(f"Target '{target}' has {n_classes} distinct values; pick a different target "
                                 "or use regression for a numeric target.")
    if len(work) < MIN_ROWS:
        raise PredictIQError(f"Only {len(work)} rows remain after cleaning; at least {MIN_ROWS} are needed.")
    steps.append({"title": "Prediction task",
                  "detail": f"'{target}' will be predicted as a {task} problem"
                            + (f" with {work[target].nunique()} classes." if task == "classification" else ".")})

    # --- encoding / scaling summary ---------------------------------------------
    prep = build_preprocessor(num_cols, cat_cols, cfg)
    prep.fit(work[features])
    n_encoded = prep.transform(work[features].head(50)).shape[1]
    steps.append({"title": "Encoding" if cat_cols else "Encoding (not needed)",
                  "detail": (f"{len(cat_cols)} categorical column(s) one-hot encoded; "
                             f"models will see {n_encoded} numeric input columns.") if cat_cols
                  else "All features are already numeric."})
    steps.append({"title": "Feature scaling",
                  "detail": "Numeric features standardised (mean 0, std 1)." if cfg.get("scale", True) and num_cols
                  else "Skipped."})

    work = work.reset_index(drop=True)
    if task == "classification":
        work[target] = _label_series(work[target])
        s.class_names = sorted(work[target].unique().tolist())
    else:
        work[target] = work[target].astype(float)
        s.class_names = []

    s.clean, s.cfg, s.target, s.task = work, {**cfg, "task": task}, target, task
    s.features, s.num_cols, s.cat_cols = features, num_cols, cat_cols
    s.trained, s.importance_cache = None, {}

    return {
        "target": target, "task": task, "rows_before": n0, "rows_after": len(work),
        "features": features, "numeric_features": num_cols, "categorical_features": cat_cols,
        "dropped_columns": dropped, "steps": steps, "encoded_features": n_encoded,
        "missing_remaining": remaining, "duplicates_removed": removed_dups,
        "class_names": s.class_names, "preview": preview_rows(work),
        "available_models": available_models(task),
    }


def build_preprocessor(num_cols: list[str], cat_cols: list[str], cfg: dict) -> ColumnTransformer:
    num_strategy = cfg.get("numeric_missing", "median")
    num_strategy = num_strategy if num_strategy in ("mean", "median") else "median"
    num = Pipeline([
        ("impute", SimpleImputer(strategy=num_strategy)),
        ("scale", StandardScaler() if cfg.get("scale", True) else "passthrough"),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = []
    if num_cols:
        transformers.append(("num", num, num_cols))
    if cat_cols:
        transformers.append(("cat", cat, cat_cols))
    return ColumnTransformer(transformers)


# --------------------------------------------------------------------------- #
# 3. Exploratory data analysis
# --------------------------------------------------------------------------- #
def _hist(vals: pd.Series, bins: int | None = None) -> dict:
    vals = vals.dropna().astype(float)
    if vals.empty:
        return {"edges": [], "counts": []}
    bins = bins or int(np.clip(round(math.sqrt(len(vals))), 5, 20))
    counts, edges = np.histogram(vals, bins=bins)
    return {"edges": [_r(e, 4) for e in edges], "counts": counts.tolist()}


def _box(vals: pd.Series) -> dict:
    v = vals.dropna().astype(float)
    q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = v[(v >= lo_f) & (v <= hi_f)]
    out = v[(v < lo_f) | (v > hi_f)]
    return {"min": _r(v.min()), "q1": _r(q1), "median": _r(med), "q3": _r(q3), "max": _r(v.max()),
            "whisker_lo": _r(inside.min() if len(inside) else v.min()),
            "whisker_hi": _r(inside.max() if len(inside) else v.max()),
            "n_outliers": int(len(out)), "outliers": [_r(x) for x in out.head(30).tolist()]}


def eda(s: Session) -> dict:
    if s.clean is None:
        raise PredictIQError("Run preprocessing first.")
    df, target = s.clean, s.target
    num_cols = list(s.num_cols)
    target_numeric = s.task == "regression"
    stat_cols = num_cols + ([target] if target_numeric else [])

    stats = []
    for c in stat_cols:
        v = df[c].dropna()
        b = _box(v)
        stats.append({
            "name": c, "count": int(v.count()), "missing": int(df[c].isna().sum()),
            "mean": _r(v.mean()), "std": _r(v.std()), "min": _r(v.min()), "q1": b["q1"],
            "median": b["median"], "q3": b["q3"], "max": _r(v.max()),
            "skew": _r(v.skew(), 2), "outliers": b["n_outliers"], "is_target": c == target,
        })

    hist_cols = stat_cols[:16]
    histograms = [{"name": c, **_hist(df[c])} for c in hist_cols]
    boxes = [{"name": c, **_box(df[c])} for c in hist_cols]

    categoricals = []
    for c in s.cat_cols[:10]:
        vc = df[c].value_counts(dropna=False).head(10)
        categoricals.append({"name": c, "unique": int(df[c].nunique()),
                             "values": [{"label": "(missing)" if pd.isna(k) else str(k), "count": int(v)}
                                        for k, v in vc.items()]})

    # target distribution
    if s.task == "classification":
        vc = df[target].value_counts()
        target_dist = {"type": "classes",
                       "values": [{"label": str(k), "count": int(v), "pct": _r(100 * v / len(df), 1)}
                                  for k, v in vc.items()]}
        target_num = pd.Series(pd.Categorical(df[target], categories=s.class_names).codes, index=df.index,
                               dtype=float)
    else:
        target_dist = {"type": "numeric", **_hist(df[target])}
        target_num = df[target]

    # correlations
    corr_cols = stat_cols[:15]
    correlation = {"columns": corr_cols, "matrix": []}
    if len(corr_cols) >= 2:
        m = df[corr_cols].corr()
        correlation["matrix"] = [[_r(v, 2) for v in row] for row in m.values.tolist()]
    target_corr = []
    for c in num_cols:
        if df[c].nunique() > 1 and target_num.nunique() > 1:
            target_corr.append({"name": c, "corr": _r(df[c].corr(target_num), 3)})
    target_corr = [t for t in target_corr if t["corr"] is not None]
    target_corr.sort(key=lambda t: -abs(t["corr"]))

    group_means = []
    if s.task == "classification" and len(s.class_names) <= 6:
        for c in num_cols[:8]:
            g = df.groupby(target)[c].mean()
            group_means.append({"name": c, "values": [{"label": str(k), "mean": _r(v)} for k, v in g.items()]})

    # plain-language insights
    insights = []
    total_missing = int(df[s.features].isna().sum().sum())
    if total_missing:
        top = df[s.features].isna().sum().sort_values(ascending=False)
        top = top[top > 0].head(3)
        insights.append("Missing values remain in " + ", ".join(f"{k} ({v})" for k, v in top.items())
                        + " - they are filled automatically during model training.")
    if s.task == "classification":
        vc = df[target].value_counts(normalize=True)
        if vc.min() < 0.2:
            insights.append(f"Classes are imbalanced: '{vc.idxmin()}' makes up only {vc.min():.0%} of rows. "
                            "Accuracy alone can be misleading - check precision, recall and F1.")
        else:
            insights.append("Classes are reasonably balanced: " +
                            ", ".join(f"{k} {v:.0%}" for k, v in vc.items()) + ".")
    for st in stats:
        if st["outliers"] and not st["is_target"] and st["outliers"] >= max(3, 0.02 * len(df)):
            insights.append(f"{st['name']} has {st['outliers']} potential outlier(s) (box-plot rule).")
        if st["skew"] is not None and abs(st["skew"]) > 1.5 and not st["is_target"]:
            insights.append(f"{st['name']} is strongly skewed ({st['skew']:+.1f}).")
    if len(corr_cols) >= 2:
        m = df[corr_cols].corr().abs()
        seen = set()
        for i, a in enumerate(corr_cols):
            for j, b in enumerate(corr_cols):
                if j > i and m.iloc[i, j] > 0.85 and (a, b) not in seen:
                    seen.add((a, b))
                    insights.append(f"{a} and {b} are highly correlated ({df[a].corr(df[b]):+.2f}); they carry "
                                    "overlapping information.")
    if target_corr:
        t = target_corr[0]
        insights.append(f"The numeric feature most correlated with {target} is {t['name']} ({t['corr']:+.2f}).")

    return jsonable({
        "rows": len(df), "target": target, "task": s.task, "stats": stats, "histograms": histograms,
        "boxes": boxes, "categoricals": categoricals, "target_distribution": target_dist,
        "correlation": correlation, "target_correlation": target_corr, "group_means": group_means,
        "insights": insights[:12],
    })


# --------------------------------------------------------------------------- #
# 4. Model training and comparison
# --------------------------------------------------------------------------- #
def _model_pipeline(s: Session, key: str) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(s.num_cols, s.cat_cols, s.cfg)),
                     ("model", registry(s.task)[key][2]())])


def train(s: Session, model_keys: list[str] | None, test_size: float, cv_folds: int) -> dict:
    if s.clean is None:
        raise PredictIQError("Run preprocessing first.")
    reg = registry(s.task)
    model_keys = model_keys or list(reg)
    bad = [k for k in model_keys if k not in reg]
    if bad:
        raise PredictIQError(f"Unknown model(s) for a {s.task} task: {', '.join(bad)}")
    if not model_keys:
        raise PredictIQError("Select at least one model.")

    df = s.clean
    sampled = False
    if len(df) > MAX_TRAIN_ROWS:
        df = df.sample(MAX_TRAIN_ROWS, random_state=SEED)
        sampled = True
    X = df[s.features]
    clf = s.task == "classification"
    if clf:
        le = LabelEncoder().fit(s.class_names)
        y = pd.Series(le.transform(df[s.target]), index=df.index)
    else:
        y = df[s.target].astype(float)

    stratify = y if clf else None
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=SEED, stratify=stratify)
    except ValueError:  # a class too small to stratify
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=SEED)

    n_classes = len(s.class_names)
    binary = clf and n_classes == 2
    primary = "f1" if clf else "r2"
    scoring = ("f1" if binary else "f1_weighted") if clf else "r2"
    if clf:
        min_class = int(y_tr.value_counts().min())
        folds = max(2, min(cv_folds, min_class)) if min_class >= 2 else 0
        splitter = StratifiedKFold(folds, shuffle=True, random_state=SEED) if folds else None
    else:
        folds = max(2, min(cv_folds, len(y_tr) // 5))
        splitter = KFold(folds, shuffle=True, random_state=SEED)

    results, fitted = [], {}
    for key in model_keys:
        name = reg[key][0]
        t0 = time.time()
        try:
            pipe = _model_pipeline(s, key).fit(X_tr, y_tr)
            pred = pipe.predict(X_te)
            m: dict[str, Any] = {}
            if clf:
                avg = "binary" if binary else "weighted"
                m["accuracy"] = accuracy_score(y_te, pred)
                m["precision"] = precision_score(y_te, pred, average=avg, zero_division=0)
                m["recall"] = recall_score(y_te, pred, average=avg, zero_division=0)
                m["f1"] = f1_score(y_te, pred, average=avg, zero_division=0)
                if binary and hasattr(pipe, "predict_proba"):
                    try:
                        m["roc_auc"] = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
                    except ValueError:
                        pass
            else:
                mse = mean_squared_error(y_te, pred)
                m.update(mae=mean_absolute_error(y_te, pred), mse=mse, rmse=math.sqrt(mse),
                         r2=r2_score(y_te, pred))
            cv_mean = cv_std = None
            if splitter is not None:
                try:
                    cvs = cross_val_score(_model_pipeline(s, key), X_tr, y_tr, cv=splitter, scoring=scoring)
                    cv_mean, cv_std = float(cvs.mean()), float(cvs.std())
                except Exception:
                    pass
            fitted[key] = pipe
            results.append({"key": key, "name": name, "metrics": m, "primary": m[primary],
                            "cv_mean": cv_mean, "cv_std": cv_std, "seconds": round(time.time() - t0, 2)})
        except Exception as e:  # one failing model must not sink the comparison
            results.append({"key": key, "name": name, "error": str(e)[:200]})

    ok = [r for r in results if "error" not in r]
    if not ok:
        raise PredictIQError("No model could be trained: " + results[0].get("error", "unknown error"))
    ok.sort(key=lambda r: (-(r["primary"] if r["primary"] is not None else -1e9),
                           -(r["cv_mean"] if r["cv_mean"] is not None else -1e9)))
    best = ok[0]
    for i, r in enumerate(ok):
        r["rank"] = i + 1
        r["is_best"] = i == 0
    results = ok + [r for r in results if "error" in r]

    # detail for the best model
    best_pipe = fitted[best["key"]]
    best_pred = best_pipe.predict(X_te)
    detail: dict[str, Any] = {}
    if clf:
        detail["confusion_matrix"] = {"labels": s.class_names,
                                      "matrix": confusion_matrix(y_te, best_pred, labels=range(n_classes)).tolist()}
        if binary:
            detail["positive_class"] = s.class_names[1]
    else:
        idx = np.random.RandomState(SEED).permutation(len(y_te))[:300]
        detail["pred_vs_actual"] = [[_r(a, 4), _r(p, 4)] for a, p in zip(y_te.values[idx], best_pred[idx])]

    # reference values used for explaining single predictions
    baseline = {c: float(X_tr[c].median()) for c in s.num_cols}
    baseline.update({c: X_tr[c].mode(dropna=True).iloc[0] for c in s.cat_cols if X_tr[c].notna().any()})

    s.trained = {
        "models": fitted, "results": results, "best": best["key"], "primary": primary,
        "X_te": X_te, "y_te": y_te, "X_tr": X_tr, "baseline": baseline, "n_classes": n_classes,
        "binary": binary,
        "rmse": next((r["metrics"]["rmse"] for r in ok if r["key"] == best["key"] and not clf), None),
    }
    s.importance_cache = {}
    return jsonable({
        "task": s.task, "primary_metric": {"f1": "F1-score", "r2": "R²"}[primary],
        "average": None if not clf else ("binary (positive class: %s)" % s.class_names[1] if binary else "weighted"),
        "train_rows": len(X_tr), "test_rows": len(X_te), "cv_folds": folds or None, "sampled": sampled,
        "results": results, "best": best["key"], "best_name": best["name"], "detail": detail,
        "summary": _comparison_summary(s, ok),
    })


def _comparison_summary(s: Session, ok: list[dict]) -> str:
    b = ok[0]
    metric = "F1-score" if s.task == "classification" else "R²"
    txt = f"{b['name']} performed best on held-out data ({metric} {b['primary']:.3f})"
    if len(ok) > 1:
        txt += f", ahead of {ok[1]['name']} ({ok[1]['primary']:.3f})"
    txt += "."
    if b["cv_mean"] is not None and abs(b["cv_mean"] - b["primary"]) > 0.1:
        txt += (f" Note: its cross-validation score ({b['cv_mean']:.3f}) differs noticeably from the test score, "
                "so the estimate is not very stable - the dataset may be small.")
    return txt


# --------------------------------------------------------------------------- #
# 5. Feature importance
# --------------------------------------------------------------------------- #
def importance(s: Session, model_key: str | None = None) -> dict:
    t = _require_trained(s)
    key = model_key or t["best"]
    if key not in t["models"]:
        raise PredictIQError(f"Model '{key}' was not trained.")
    if key in s.importance_cache:
        return s.importance_cache[key]
    X_te, y_te = t["X_te"], t["y_te"]
    if len(X_te) > 2000:
        idx = X_te.sample(2000, random_state=SEED).index
        X_te, y_te = X_te.loc[idx], y_te.loc[idx]
    scoring = ("f1" if t["binary"] else "f1_weighted") if s.task == "classification" else "r2"
    res = permutation_importance(t["models"][key], X_te, y_te, scoring=scoring, n_repeats=10,
                                 random_state=SEED, n_jobs=1)
    raw = np.clip(res.importances_mean, 0, None)
    total = raw.sum()
    items = [{"feature": f, "importance": float(res.importances_mean[i]), "std": float(res.importances_std[i]),
              "percent": float(100 * raw[i] / total) if total > 0 else 0.0}
             for i, f in enumerate(X_te.columns)]
    items.sort(key=lambda d: -d["importance"])
    name = registry(s.task)[key][0]
    metric = "F1-score" if s.task == "classification" else "R²"
    if items and total > 0:
        top = items[0]
        summary = (f"For {name}, shuffling '{top['feature']}' hurts the {metric} the most "
                   f"(a drop of {top['importance']:.3f}), so it influences predictions the most.")
    else:
        summary = "No feature clearly changes the model's score when shuffled - the model may be weak."
    out = jsonable({"model": key, "model_name": name, "method": "Permutation importance on the held-out test set",
                    "metric": metric, "items": items, "summary": summary})
    s.importance_cache[key] = out
    return out


# --------------------------------------------------------------------------- #
# 6. Prediction
# --------------------------------------------------------------------------- #
def _require_trained(s: Session) -> dict:
    if not s.trained:
        raise PredictIQError("Train the models first.")
    return s.trained


def schema(s: Session) -> dict:
    t = _require_trained(s)
    X = t["X_tr"]
    fields = []
    for c in s.features:
        if c in s.num_cols:
            fields.append({"name": c, "type": "numeric", "min": _r(X[c].min()), "max": _r(X[c].max()),
                           "default": _r(t["baseline"][c])})
        else:
            vals = X[c].value_counts().head(MAX_CATEGORIES).index.tolist()
            fields.append({"name": c, "type": "categorical", "choices": vals,
                           "default": t["baseline"].get(c, vals[0] if vals else "")})
    return jsonable({
        "target": s.target, "task": s.task, "fields": fields, "class_names": s.class_names,
        "models": [{"key": r["key"], "name": r["name"], "is_best": r.get("is_best", False)}
                   for r in t["results"] if "error" not in r],
        "best": t["best"],
    })


def _row_frame(s: Session, values: dict) -> tuple[pd.DataFrame, list[str]]:
    row, missing = {}, []
    for c in s.features:
        v = values.get(c)
        blank = v is None or (isinstance(v, str) and v.strip() == "")
        if c in s.num_cols:
            if blank:
                row[c] = np.nan
                missing.append(c)
            else:
                try:
                    row[c] = float(v)
                except (TypeError, ValueError):
                    raise PredictIQError(f"'{c}' must be a number (got {v!r}).")
        else:
            if blank:
                row[c] = np.nan
                missing.append(c)
            else:
                row[c] = str(v)
    df = pd.DataFrame([row], columns=s.features)
    for c in s.cat_cols:
        df[c] = df[c].astype(object)
    return df, missing


def _label(s: Session, code: int) -> Any:
    return s.class_names[int(code)]


def predict(s: Session, values: dict, model_key: str | None = None) -> dict:
    t = _require_trained(s)
    key = model_key or t["best"]
    if key not in t["models"]:
        raise PredictIQError(f"Model '{key}' was not trained.")
    row, imputed = _row_frame(s, values)
    pipe = t["models"][key]
    clf = s.task == "classification"
    out: dict[str, Any] = {"model": key, "model_name": registry(s.task)[key][0], "task": s.task,
                           "target": s.target, "imputed_fields": imputed}

    def score_rows(frame: pd.DataFrame, cls: int | None):
        if clf:
            if hasattr(pipe, "predict_proba"):
                return pipe.predict_proba(frame)[:, cls]
            return (pipe.predict(frame) == cls).astype(float)
        return pipe.predict(frame)

    if clf:
        pred = int(pipe.predict(row)[0])
        out["prediction"] = _label(s, pred)
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(row)[0]
            out["probabilities"] = [{"label": s.class_names[i], "probability": float(p)} for i, p in enumerate(proba)]
            out["confidence"] = float(proba[pred])
        score_cls = pred
    else:
        out["prediction"] = float(pipe.predict(row)[0])
        if t.get("rmse") is not None:
            out["typical_error"] = float(t["rmse"])
        score_cls = None

    # what-if explanation: replace each feature with a typical value and see how the score moves
    base = float(score_rows(row, score_cls)[0])
    variants = []
    for c in s.features:
        v = row.copy()
        v[c] = t["baseline"].get(c, np.nan)
        if c in s.cat_cols:
            v[c] = v[c].astype(object)
        variants.append(v)
    scores = score_rows(pd.concat(variants, ignore_index=True), score_cls)
    contrib = []
    for c, sc in zip(s.features, scores):
        shown = row.iloc[0][c]
        contrib.append({"feature": c, "value": None if pd.isna(shown) else (float(shown) if c in s.num_cols else str(shown)),
                        "typical": t["baseline"].get(c), "effect": float(base - sc)})
    contrib.sort(key=lambda d: -abs(d["effect"]))
    out["explanation"] = {
        "basis": (f"change in probability of '{out['prediction']}'" if clf else f"change in predicted {s.target}"),
        "items": contrib,
    }

    # what the other trained models say
    others = []
    for k, p in t["models"].items():
        try:
            v = p.predict(row)[0]
            others.append({"key": k, "name": registry(s.task)[k][0],
                           "prediction": _label(s, v) if clf else float(v)})
        except Exception:
            pass
    out["all_models"] = others
    return jsonable(out)


def predict_frame(s: Session, df: pd.DataFrame, model_key: str | None = None) -> pd.DataFrame:
    """Batch prediction for an uploaded CSV. Returns the input plus prediction columns."""
    t = _require_trained(s)
    key = model_key or t["best"]
    pipe = t["models"][key]
    missing = [c for c in s.features if c not in df.columns]
    if missing:
        raise PredictIQError("The file is missing required column(s): " + ", ".join(missing))
    X = df[s.features].copy()
    for c in s.cat_cols:
        X[c] = _to_str_nan(X[c])
    for c in s.num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    out = df.copy()
    pred = pipe.predict(X)
    if s.task == "classification":
        out[f"predicted_{s.target}"] = [_label(s, p) for p in pred]
        if hasattr(pipe, "predict_proba"):
            out["confidence"] = np.round(pipe.predict_proba(X).max(axis=1), 4)
    else:
        out[f"predicted_{s.target}"] = np.round(pred, 4)
    return out


def export_model(s: Session, model_key: str | None = None) -> dict:
    t = _require_trained(s)
    key = model_key or t["best"]
    return {"pipeline": t["models"][key], "model": key, "target": s.target, "task": s.task,
            "features": s.features, "numeric_features": s.num_cols, "categorical_features": s.cat_cols,
            "class_names": s.class_names}
