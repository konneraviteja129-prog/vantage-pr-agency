"""
Week 4: baseline model + feature engineering.

  python week4_baseline.py --data data.csv --target label
  python week4_baseline.py --data data.csv --target score --task regression
  python week4_baseline.py --data data.csv --target label --drop user_id --time-col created_at

Feature engineering (all fitted on the training split only, so nothing leaks):
  nulls      numeric -> median (+ "was missing" flag); categorical -> "missing"
  encoding   categorical -> one-hot (rare values grouped); text -> TF-IDF
  scaling    numeric -> standardised (mean 0, sd 1)
  dates      date columns -> year, month, day of week, hour
  dropped    ID-like and very high-cardinality columns (listed in the report)

Models: a "predict the majority/mean" floor, Logistic/Ridge regression, Decision tree.
Outputs (outputs/week4/): baseline_report.md, metrics.json, best_model.joblib
"""
import argparse
import json
import pathlib
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")
OUT = pathlib.Path("outputs/week4")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def load(path):
    p = pathlib.Path(path)
    if p.suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    try:
        return pd.read_csv(p)
    except UnicodeDecodeError:
        return pd.read_csv(p, encoding="latin-1")


def expand_dates(X):
    """Turn date-like columns into numeric parts. Returns new X and the columns used."""
    used = []
    for c in list(X.columns):
        s = X[c]
        is_dt = pd.api.types.is_datetime64_any_dtype(s)
        if not is_dt and not pd.api.types.is_numeric_dtype(s) and re.search(r"date|time|created|stamp", c, re.I):
            parsed = pd.to_datetime(s, errors="coerce", utc=True)
            is_dt, s = parsed.notna().mean() > 0.9, parsed
        if is_dt:
            s = pd.to_datetime(s, utc=True, errors="coerce")
            for part in ("year", "month", "dayofweek", "hour"):
                X[f"{c}_{part}"] = getattr(s.dt, part)
            X = X.drop(columns=c)
            used.append(c)
    return X, used


def column_types(X):
    n, num, cat, txt, dropped = len(X), [], [], [], []
    for c in X.columns:
        s, nun = X[c], X[c].nunique(dropna=True)
        if pd.api.types.is_bool_dtype(s):
            cat.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            is_int = pd.api.types.is_integer_dtype(s)
            if is_int and nun > 0.95 * n:
                dropped.append((c, "ID-like"))
            elif is_int and nun <= 10:
                cat.append(c)
            else:
                num.append(c)
        else:
            avg = s.dropna().astype(str).str.len().mean() if s.notna().any() else 0
            if nun > 0.95 * n and avg < 40:
                dropped.append((c, "ID-like"))
            elif avg >= 40:
                txt.append(c)
            elif nun <= max(20, 0.05 * n):
                cat.append(c)
            else:
                dropped.append((c, "high-cardinality categorical"))
    return num, cat, txt, dropped


def build_preprocessor(num, cat, txt):
    parts = []
    if num:
        parts.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5))]), cat))
    for c in txt:
        parts.append((f"text_{c}", TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                                                   min_df=2, stop_words="english"), c))
    return ColumnTransformer(parts, sparse_threshold=0.3)


def models(task):
    if task == "regression":
        return {"Mean baseline (floor)": DummyRegressor(),
                "Ridge regression": Ridge(alpha=1.0),
                "Decision tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=5,
                                                       random_state=SEED)}
    return {"Majority class (floor)": DummyClassifier(strategy="most_frequent"),
            "Logistic regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5,
                                                    class_weight="balanced", random_state=SEED)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--task", choices=["classification", "regression"], default=None)
    ap.add_argument("--drop", default="", help="comma-separated columns to ignore")
    ap.add_argument("--time-col", default=None, help="split by time (oldest rows train)")
    ap.add_argument("--test-size", type=float, default=0.2)
    a = ap.parse_args()

    df = load(a.data)
    if a.target not in df.columns:
        raise SystemExit(f"Target '{a.target}' not found. Columns: {list(df.columns)}")
    df = df.dropna(subset=[a.target]).reset_index(drop=True)
    if a.time_col:
        df = df.assign(_t=pd.to_datetime(df[a.time_col], errors="coerce", utc=True)) \
               .sort_values("_t").drop(columns="_t").reset_index(drop=True)

    y = df[a.target]
    task = a.task or ("regression" if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15
                      else "classification")
    X = df.drop(columns=[a.target] + [c for c in a.drop.split(",") if c])
    X, date_cols = expand_dates(X)
    num, cat, txt, dropped = column_types(X)
    for c in cat:   # mixed int/str categories break one-hot encoding, so use strings
        X[c] = X[c].map(lambda v: v if pd.isna(v) else str(v))
    for c in txt:
        X[c] = X[c].fillna("").astype(str)
    X = X[num + cat + txt]

    strat = y if task == "classification" and y.value_counts().min() >= 2 and not a.time_col else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=a.test_size, random_state=SEED,
                                          shuffle=not a.time_col, stratify=strat)

    results, fitted = {}, {}
    for name, est in models(task).items():
        pipe = Pipeline([("prep", build_preprocessor(num, cat, txt)), ("model", est)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        if task == "classification":
            r = {"accuracy": accuracy_score(yte, pred),
                 "macro_f1": f1_score(yte, pred, average="macro"),
                 "weighted_f1": f1_score(yte, pred, average="weighted")}
            if yte.nunique() == 2 and hasattr(pipe, "predict_proba"):
                r["roc_auc"] = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
            scoring = "f1_macro"
        else:
            r = {"rmse": mean_squared_error(yte, pred) ** 0.5,
                 "mae": mean_absolute_error(yte, pred), "r2": r2_score(yte, pred)}
            scoring = "neg_root_mean_squared_error"
        k = min(5, int(ytr.value_counts().min())) if task == "classification" else 5
        if k >= 2:
            cv = cross_val_score(pipe, Xtr, ytr, cv=k, scoring=scoring)
            r["cv_" + ("macro_f1" if task == "classification" else "rmse")] = float(
                cv.mean() if task == "classification" else -cv.mean())
        results[name], fitted[name] = {k_: round(float(v), 4) for k_, v in r.items()}, (pipe, pred)

    real = [m for m in results if "floor" not in m]
    key = "macro_f1" if task == "classification" else "rmse"
    best = (max if task == "classification" else min)(real, key=lambda m: results[m][key])
    joblib.dump(fitted[best][0], OUT / "best_model.joblib")
    (OUT / "metrics.json").write_text(json.dumps(
        {"task": task, "best": best, "results": results}, indent=2))

    L = ["# Week 4: Baseline Model & Feature Engineering\n",
         f"- Data: `{a.data}` ({len(df):,} rows), target `{a.target}`, task **{task}**",
         f"- Split: {len(Xtr):,} train / {len(Xte):,} test"
         + (" (by time, oldest rows train)" if a.time_col else " (stratified, seed 42)" if strat is not None else " (seed 42)"),
         "\n## Feature engineering",
         f"- Numeric ({len(num)}): median imputation + missing flag, standard scaling: {num}",
         f"- Categorical ({len(cat)}): 'missing' fill + one-hot (rare values grouped): {cat}",
         f"- Text ({len(txt)}): TF-IDF, up to 5,000 uni/bi-grams: {txt}",
         f"- Date columns expanded to year/month/day of week/hour: {date_cols}",
         f"- Dropped: {dropped or 'none'}", "\n## Baseline results (held-out test set)"]
    cols = sorted({k for r in results.values() for k in r})
    L += ["| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    L += [f"| {m} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for m, r in results.items()]
    L.append(f"\n**Best baseline: {best}** (by {key}). `cv_*` columns are cross-validated on the training split.")
    if task == "classification":
        pred = fitted[best][1]
        L += ["\n### Per-class report (best model)", "```",
              classification_report(yte, pred, zero_division=0), "```",
              "### Confusion matrix (rows = true, columns = predicted)", "```",
              str(pd.DataFrame(confusion_matrix(yte, pred, labels=sorted(y.unique())),
                               index=sorted(y.unique()), columns=sorted(y.unique()))), "```",
              "\nAccuracy can look high on imbalanced data. Compare it with the majority-class floor and use macro-F1 as the main metric."]
    else:
        L.append("\nThe model must beat the mean-baseline floor to be useful.")
    floor = results[[m for m in results if "floor" in m][0]][key]
    if (task == "classification" and results[best][key] <= floor) or \
       (task == "regression" and results[best][key] >= floor):
        L.append(f"\n**WARNING: no model beats the floor on {key}. The features carry little signal, or the target needs rethinking.**")
    L += ["\n## Next steps", "- Try gradient boosting and sentence embeddings against this baseline",
          "- Tune hyper-parameters with cross-validation", "- Error analysis on the worst predictions"]
    (OUT / "baseline_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
