"""Fitted coefficients and intercept for the logistic-regression configurations.

Reviewer CW, point 11: the reported operating characteristics are for a logistic
regression fitted here to the summed James score, not for the original published
score's probability mapping. Without this model's coefficients nobody can apply
it to a new patient or check our numbers, so TRIPOD+AI item 22 is not met by
Table 1 alone -- Table 1 specifies the James points, not the model fitted to them.

One model is fitted per outer fold, so there is no single coefficient vector.
This writes every fold's values plus their mean and SD, which is what the paper
should report alongside a statement that predictions come from fold-specific
models applied out of fold.

Reads the pickles already written by cross_validation._save_fold_artifacts; it
refits nothing. Coefficients are model parameters, not patient data, so the CSV
is safe to bring off the server.

    python -m src.analysis.model_coefficients \
        --results-dir experiments/results/paper/deep \
        --output-dir reports/deep
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd


def _fold_models(experiment_dir):
    """(fold_number, fitted_estimator) for each fold, in fold order."""
    out = []
    for path in sorted(glob.glob(os.path.join(experiment_dir, "fold_*_model.pkl"))):
        base = os.path.basename(path)
        try:
            fold = int(base.split("_")[1])
        except (IndexError, ValueError):
            continue
        with open(path, "rb") as fh:
            out.append((fold, pickle.load(fh)))
    return sorted(out, key=lambda t: t[0])


def _feature_names(experiment_dir, n_coef):
    """Column names for the fitted coefficients, if the fold recorded them."""
    candidates = sorted(glob.glob(os.path.join(experiment_dir, "fold_*_feature_names.json")))
    for path in candidates[:1]:
        if os.path.exists(path):
            import json
            with open(path) as fh:
                names = json.load(fh)
            if len(names) == n_coef:
                return list(names)
    return [f"x{i}" for i in range(n_coef)]


def extract_one(experiment_dir):
    """Long-format coefficients for one experiment; None if it is not a logreg."""
    models = _fold_models(experiment_dir)
    if not models:
        return None
    if not all(hasattr(m, "coef_") for _, m in models):
        return None

    label = os.path.basename(experiment_dir)
    names = _feature_names(experiment_dir, models[0][1].coef_.ravel().size)
    rows = []
    for fold, model in models:
        coefs = model.coef_.ravel()
        if coefs.size != len(names):
            names = [f"x{i}" for i in range(coefs.size)]
        rows.append({"experiment": label, "fold": fold, "term": "(intercept)",
                     "value": float(np.ravel(model.intercept_)[0])})
        for name, value in zip(names, coefs):
            rows.append({"experiment": label, "fold": fold,
                         "term": name, "value": float(value)})
    return pd.DataFrame(rows)


def summarise(df):
    """Mean, SD and range across folds for every term."""
    g = df.groupby(["experiment", "term"])["value"]
    out = g.agg(mean="mean", sd="std", min="min", max="max",
                n_folds="count").reset_index()
    out["formatted"] = [f"{m:+.4f} ({s:.4f})" for m, s in zip(out["mean"], out["sd"])]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True,
                    help="directory holding the *_fold_results folders")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    frames = []
    for d in sorted(glob.glob(os.path.join(args.results_dir, "*_fold_results"))):
        df = extract_one(d)
        if df is None:
            print(f"  {os.path.basename(d)}: no linear coefficients, skipped")
            continue
        frames.append(df)
        n_terms = df[df.fold == df.fold.min()].shape[0] - 1
        print(f"  {os.path.basename(d)}: {df.fold.nunique()} folds, "
              f"{n_terms} coefficients + intercept")

    if not frames:
        print("No logistic-regression experiments found; nothing written.")
        return

    per_fold = pd.concat(frames, ignore_index=True)
    across = summarise(per_fold)
    p1 = os.path.join(args.output_dir, "logreg_coefficients_by_fold.csv")
    p2 = os.path.join(args.output_dir, "logreg_coefficients_summary.csv")
    per_fold.to_csv(p1, index=False)
    across.to_csv(p2, index=False)
    print(f"\nwrote {p1} ({len(per_fold)} rows)")
    print(f"wrote {p2} ({len(across)} rows)")

    # Aggregate trace to paste back: the James-score baseline is one coefficient
    # plus an intercept, so it fits on screen and is the one the paper reports.
    # Aggregate trace to paste back. Small models print in full; wide ones
    # print their largest terms so the log stays readable.
    for label, grp in across.groupby("experiment", sort=True):
        print(f"\n{label}  (mean (SD) across folds)")
        shown = grp if len(grp) <= 13 else pd.concat([
            grp[grp.term == "(intercept)"],
            grp[grp.term != "(intercept)"].reindex(
                grp[grp.term != "(intercept)"]["mean"].abs()
                   .sort_values(ascending=False).index).head(12)])
        for _, r in shown.iterrows():
            print(f"    {r['term']:<34} {r['formatted']}")
        if len(grp) > len(shown):
            print(f"    ... {len(grp) - len(shown)} further terms in the CSV")


if __name__ == "__main__":
    main()
