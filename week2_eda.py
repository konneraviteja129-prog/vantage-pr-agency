"""
Week 2: Problem definition & data understanding.

Usage:
  python week2_eda.py --data data.csv --target label      # supervised
  python week2_eda.py --data data.csv                     # no target -> clustering

Writes outputs/week2/week2_report.md plus PNG charts. Auto-filled sections come
from your data; sections marked [FILL IN] come from the AI brief.
"""
import argparse
import pathlib
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
OUT = pathlib.Path("outputs/week2")
OUT.mkdir(parents=True, exist_ok=True)


def load(path):
    p = pathlib.Path(path)
    if p.suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if p.suffix == ".json":
        return pd.read_json(p)
    try:
        return pd.read_csv(p)
    except UnicodeDecodeError:
        return pd.read_csv(p, encoding="latin-1")


def infer_types(df, target):
    n, types = len(df), {}
    for c in df.columns:
        s, nun = df[c], df[c].nunique(dropna=True)
        if c == target:
            types[c] = "target"
        elif pd.api.types.is_datetime64_any_dtype(s):
            types[c] = "datetime"
        elif pd.api.types.is_bool_dtype(s):
            types[c] = "boolean"
        elif pd.api.types.is_numeric_dtype(s):
            is_int = pd.api.types.is_integer_dtype(s)
            if is_int and nun > 0.95 * n:
                types[c] = "id-like (drop)"
            elif is_int and nun <= 10:
                types[c] = "categorical (numeric code)"
            else:
                types[c] = "numeric"
        else:
            txt = s.dropna().astype(str)
            avg = txt.str.len().mean() if len(txt) else 0
            looks_date = re.search(r"date|time|created|stamp", c, re.I) and \
                pd.to_datetime(txt.head(50), errors="coerce").notna().mean() > 0.9
            if looks_date:
                types[c] = "datetime"
            elif nun > 0.95 * n and avg < 40:
                types[c] = "id-like (drop)"
            elif avg >= 40:
                types[c] = "text"
            elif nun <= max(20, 0.05 * n):
                types[c] = "categorical"
            else:
                types[c] = "high-cardinality categorical"
    return types


def infer_task(df, target):
    if target is None:
        return "clustering (no target column given)"
    s = df[target].dropna()
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 15:
        return "regression"
    return "binary classification" if s.nunique() == 2 else "multiclass classification"


def approaches(task, types):
    has_text = "text" in types.values()
    if task.startswith("clustering"):
        return [
            ("KMeans on sentence embeddings (or TF-IDF + SVD)",
             "Fast, simple baseline; k chosen with silhouette score.",
             "Needs k up front; assumes round clusters."),
            ("BERTopic (UMAP + HDBSCAN)",
             "Finds the number of groups itself and gives readable keywords; "
             "builds on the Week 1 work.",
             "Many outliers on small data; results vary between runs."),
            ("Gaussian Mixture / hierarchical clustering",
             "Soft assignments or a cluster tree, useful for overlapping themes.",
             "Harder to explain to a non-technical client."),
        ]
    if task == "regression":
        return [
            ("Ridge / ElasticNet regression (baseline)",
             "Interpretable, fast, shows how much signal is linear.",
             "Misses non-linear effects."),
            ("Gradient boosting (LightGBM / XGBoost / RandomForest)",
             "Strong on mixed tabular data with little tuning.",
             "Less interpretable; needs SHAP for explanations."),
            ("Text embeddings + regressor" if has_text else "Small neural network (MLP)",
             "Adds meaning from text columns." if has_text else
             "Captures complex interactions if data is large.",
             "Can overfit on small datasets."),
        ]
    return [
        ("TF-IDF + Logistic Regression (baseline)" if has_text
         else "Logistic Regression (baseline)",
         "Quick, interpretable baseline to beat.", "Limited on nuanced language."
         if has_text else "Misses non-linear effects."),
        ("Gradient boosting (LightGBM / XGBoost / RandomForest)",
         "Strong on mixed tabular features; handles class weights.",
         "Less interpretable; tune to avoid overfitting."),
        ("Sentence embeddings + classifier / fine-tuned DistilBERT" if has_text
         else "Small neural network (MLP)",
         "Best at understanding tone and context in text." if has_text
         else "Can capture complex interactions.",
         "Needs more compute and enough labelled data."),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", default=None)
    a = ap.parse_args()

    df = load(a.data)
    if a.target and a.target not in df.columns:
        raise SystemExit(f"Target '{a.target}' not in columns: {list(df.columns)}")
    types = infer_types(df, a.target)
    task = infer_task(df, a.target)
    L = ["# Week 2: Problem Definition & Data Understanding\n"]

    L += ["## 1. AI brief review [FILL IN]",
          "- Client / business goal: [FILL IN]",
          "- Question the model must answer: [FILL IN]",
          "- Success metric agreed with client: [FILL IN]",
          "- Constraints (data, time, privacy, explainability): [FILL IN]\n"]

    L += ["## 2. Dataset overview",
          f"- File: `{a.data}`",
          f"- Rows: {len(df):,} | Columns: {df.shape[1]}",
          f"- Duplicate rows: {int(df.duplicated().sum())}",
          f"- Columns with missing values: {int((df.isna().sum() > 0).sum())}\n"]

    L += ["## 3. ML task type",
          f"- **Inferred: {task}** (target: `{a.target}`)" if a.target else
          f"- **Inferred: {task}**",
          "- Confirm against the brief before modelling.\n"]

    L += ["## 4. Class balance / target distribution"]
    if a.target and task != "regression":
        vc = df[a.target].value_counts(dropna=False)
        pct = (vc / vc.sum() * 100).round(1)
        L += ["| Class | Count | % |", "|---|---|---|"]
        L += [f"| {k} | {v} | {pct[k]} |" for k, v in vc.items()]
        ratio = vc.max() / max(vc.min(), 1)
        flag = "IMBALANCED" if ratio > 3 or pct.min() < 10 else "reasonably balanced"
        L.append(f"\n- Majority:minority ratio = {ratio:.1f}:1 → **{flag}**")
        if flag == "IMBALANCED":
            L.append("- Use macro-F1 / PR-AUC (not accuracy), stratified splits, "
                     "and class weights or resampling.")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            vc.plot.bar(color="#4c78a8")
            plt.title("Class balance"); plt.tight_layout()
            plt.savefig(OUT / "class_balance.png", dpi=120); plt.close()
        except Exception:
            pass
    elif a.target:
        d = df[a.target].describe().round(2)
        L.append("```\n" + d.to_string() + "\n```")
        L.append(f"\n- Skewness: {df[a.target].skew():.2f} "
                 "(|skew| > 1 → consider a log transform)")
    else:
        L.append("- No target column, so there are no classes.")
    L.append("")

    L += ["## 5. Feature types", "| Column | Type | Missing % | Unique |",
          "|---|---|---|---|"]
    for c in df.columns:
        L.append(f"| {c} | {types[c]} | {df[c].isna().mean() * 100:.1f} "
                 f"| {df[c].nunique()} |")
    L.append("")

    num = [c for c, t in types.items() if t == "numeric"]
    if a.target and pd.api.types.is_numeric_dtype(df[a.target]) and num:
        corr = df[num].corrwith(df[a.target]).abs().sort_values(ascending=False)
        L += ["### Strongest numeric links to the target"]
        L += [f"- {k}: {v:.2f}" for k, v in corr.head(5).items()]
        if (corr > 0.95).any():
            L.append("- WARNING: a correlation above 0.95 may be target leakage.")
        L.append("")

    L += ["## 6. Data quality notes"]
    ids = [c for c, t in types.items() if t.startswith("id-like")]
    if ids:
        L.append(f"- Drop identifier columns before modelling: {ids}")
    miss = df.isna().mean()
    for c in miss[miss > 0.3].index:
        L.append(f"- `{c}` is {miss[c] * 100:.0f}% missing: impute or drop")
    if df.duplicated().sum():
        L.append("- Remove duplicate rows before splitting train/test.")
    L.append("")

    L += ["## 7. Three potential modelling approaches"]
    for i, (name, why, risk) in enumerate(approaches(task, types), 1):
        L += [f"{i}. **{name}**", f"   - Why: {why}", f"   - Risk: {risk}"]
    L += ["", "## 8. Next steps [FILL IN]",
          "- Agree task type and metric with mentor",
          "- Build train/validation/test split and baseline model\n"]

    (OUT / "week2_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nSaved to {OUT / 'week2_report.md'}")


if __name__ == "__main__":
    main()
