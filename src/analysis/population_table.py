"""
Population description, missing-data reporting and sample-size adequacy.

Covers three things the editor did not raise but reviewers reliably do, and
which TRIPOD+AI requires:

* Table 3, regenerated from the run rather than transcribed, overall and split
  by outcome. Also emits the tested-vs-untested split used by the ascertainment
  analysis, so both tables come from the same code.

* A missing-data table (TRIPOD+AI item 11). The submitted manuscript computed
  median missingness and printed it to the console; nothing reached the paper.
  With 303 candidate variables drawn from routine care, per-variable
  missingness is material to whether the expanded feature set could have worked
  at all.

* Sample-size adequacy. 286 events against 100 selected features is ~2.9 events
  per variable, far below the classic 10 EPV heuristic and below what Riley et
  al. (Stat Med 2019) require. Reporting it pre-empts the question and,
  usefully for this manuscript, supports its own argument: an expanded feature
  set that the sample cannot support is a reason to expect no gain.
"""

from __future__ import annotations

import os
import json

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Table 3
# ---------------------------------------------------------------------------

TABLE3_CONTINUOUS = [
    ("age_admit", "Age (years)"),
    ("total_los", "Length of stay (days)"),
    ("james_score", "James score"),
    ("baseline_creatinine_raw", "Baseline creatinine (mg/dL)"),
    ("discharge_creatinine_raw", "Discharge creatinine (mg/dL)"),
    ("peak_creatinine_raw", "Peak creatinine during admission (mg/dL)"),
]

TABLE3_BINARY = [
    ("sex", "Sex (female)"),
    ("index_vars:icu_inhosp", "Received ICU care"),
    ("index_vars:icu", "ICU admitting service"),
    ("index_vars:sepsis", "Sepsis"),
    ("index_vars:cardiac_surgery", "Cardiac surgery"),
    ("index_vars:mechanical_ventilation", "Mechanical ventilation"),
    ("pre-index_vars:hypertension", "Hypertension"),
    ("pre-index_vars:diabetes", "Diabetes"),
    ("pre-index_vars:chf", "Heart failure"),
    ("pre-index_vars:pvd", "Peripheral vascular disease"),
    ("pre-index_vars:cancer", "Cancer"),
    ("pre-index_vars:mild_liver_disease", "Liver disease (mild)"),
    ("pre-index_vars:mild_severe_liver_disease", "Liver disease (severe)"),
    ("death_within_1yr", "Died within one year"),
]

TABLE3_CATEGORICAL = [
    ("highest_stage", "Highest AKI stage"),
    ("albuminuria_status_raw", "Albuminuria status"),
    ("age_admit_band", "Age category"),
]

# Rows of the submitted Table 3 this function deliberately does not reproduce:
#
# * "Primary Admitting Service". The ETL derives non-exclusive per-service
#   flags with a substring match, so a patient under two services counts under
#   both. The submitted breakdown is mutually exclusive and sums to n, so it
#   came from a different derivation and cannot be reproduced from these
#   columns without re-deriving the categorisation.
# * "Cardiovascular disease". There is no such column. `pre-hosp vars.csv`
#   supplies chf, pvd, pud, mild_liver_disease, mild_severe_liver_disease,
#   cancer, hypertension, diabetes, gout and covid_test_result, and none of
#   them is a composite cardiovascular flag.
UNREPRODUCED_TABLE3_ROWS = ("Primary Admitting Service", "Cardiovascular disease")

# Rows that are the union of several flags. `pre-hosp vars.csv` carries
# mild_liver_disease and mild_severe_liver_disease separately, and the submitted
# Table 3 reported a single "Liver disease" row at 9.2% against 5.9% for the
# mild flag alone, so it was almost certainly the union. Emitting the union
# explicitly settles it rather than leaving the two irreconcilable.
TABLE3_ANY_OF = [
    # Confirmed against population_table.ipynb, cell 12: the submitted
    # "Liver disease" row is the union of the two flags.
    ("Liver disease", ["pre-index_vars:mild_liver_disease",
                       "pre-index_vars:mild_severe_liver_disease"]),
    # population_table.ipynb, cell 12, defines this as ami OR chf OR pvd, but
    # guards each with "if in features_df.columns else None" and pre-hosp
    # vars.csv carries no ami column, so it resolved to chf OR pvd. Reproduces
    # the submitted 1,067 exactly (1,068 on the 4,692-patient cohort).
    ("Cardiovascular disease", ["pre-index_vars:ami", "pre-index_vars:chf",
                                "pre-index_vars:pvd"]),
]


# population_table.ipynb, cell 5. Matching is exact equality against each
# comma-separated token, not substring, and the list carries truncated variants
# ("Cardi", "Gener", "Gastroe") because the source field is cut at 50
# characters. Reproduced verbatim so the submitted block can be regenerated;
# its quirks are the published definition, not choices made here. Note that
# "Nephrology" appears under both Internal Medicine and Other, and that
# Orthopedics counts as Other rather than Surgery, so the groups overlap.
ADMITTING_SERVICE_MAP_AS_PUBLISHED = {
    "ICU": ["Burn", "Cardiac ICU", "ICU", "Medical ICU", "Neurology ICU"],
    "Surgery": ["Cardiac Surg", "Cardiac Surgery", "Ear Nose an",
                "Ear Nose and Throat", "General Surgery",
                "Gynecologic Oncology", "Neurosurgery", "Otolaryngology",
                "Plastic Surgery", "Spine", "Surgery", "Transplant", "Trauma",
                "Urology"],
    "Cardiology": ["Cardi", "Cardiology"],
    "Neurology": ["Neurology", "Stroke"],
    "Internal Medicine": ["General Internal Medicine", "Gastroe",
                          "Gastroenterology", "Gener", "General",
                          "General Acute", "General Inter", "General Intern",
                          "General Internal", "General Internal Medicin",
                          "Hematology", "Hospital Medicine",
                          "Infectious Disease", "Nephrology", "Pulmonary",
                          "Seniors Health", "Speci", "Specialized Geriatrics"],
    "Other": ["Nephrology", "Adult Psychiatry", "DSL4", "Eating Disorder",
              "Emerg", "Emergency Medicine", "Family Medicine", "LTC", "Ortho",
              "Orthopedics", "Physical Medicine and Re",
              "Physical Medicine and Rehabilitation",
              "Psychiatric Rehabilitation", "Pulmo"],
}


def _corrected_service_map():
    """The published mapping with two unambiguous defects repaired.

    1. "Nephrology" was listed under both Internal Medicine and Other, so those
       patients were counted twice. Cell 18 of the notebook has a commented-out
       Nephrology row, so this is a leftover from when it was its own category.
       Removed from Other: 7 patients.
    2. "Critical Care" appears in no category at all, though the ICU list holds
       Medical ICU, Cardiac ICU and Neurology ICU. Those 35 patients fell into
       the residual. Added to ICU.

    Deliberately not changed: "Orthopedics" and "Ortho" sit under Other rather
    than Surgery. That is a categorisation preference rather than a defect, and
    it moves 129 patients, so it is left for the authors to decide.
    """
    import copy

    m = copy.deepcopy(ADMITTING_SERVICE_MAP_AS_PUBLISHED)
    m["Other"] = [s for s in m["Other"] if s != "Nephrology"]
    m["ICU"] = m["ICU"] + ["Critical Care"]
    return m


ADMITTING_SERVICE_MAP = _corrected_service_map()


def admitting_service_block(features_df, group_col="ckd_stage45",
                            group_labels=("Did not progress", "Progressed"),
                            col="index_vars:admission_services",
                            output_dir=None, mapping=None, filename=None):
    """The submitted Table 3 admitting-service block, plus what it concealed.

    The submitted block sums to n and reads as mutually exclusive. It is not:
    the categories overlap, and its "Unknown" row was the residual
    n - sum(categories), which absorbs the double counting. This emits the six
    category counts, the residual for comparability with the submitted table,
    and the true number of patients with no service recorded.
    """
    if col not in features_df.columns:
        print(f"[Population] {col} absent; cannot rebuild the service block")
        return None

    df = features_df.copy()
    # Missing arrives as NaN in the real extract, but the ETL fills some
    # categorical columns with "?" and the smoke generator emits it directly,
    # so both spellings must count as "no service recorded" rather than as a
    # service that happens to match no category.
    services = (df[col].fillna("").astype(str).str.strip()
                .replace({"?": "", "nan": "", "None": ""}))
    grouping = df[group_col].astype(bool)
    groups = [("All", slice(None)), (group_labels[0], ~grouping),
              (group_labels[1], grouping)]

    def cell(mask_series, sub):
        n_pos = int(mask_series[sub].sum())
        denom = int(len(services[sub]))
        return f"{n_pos} ({n_pos / denom * 100:.1f}%)" if denom else "—"

    mapping = ADMITTING_SERVICE_MAP if mapping is None else mapping
    tokens = services.apply(lambda s: set(str(s).split(",")))
    flags = {cat: tokens.apply(lambda ts, v=vals: bool(ts & set(v)))
             for cat, vals in mapping.items()}

    rows = []
    for cat in mapping:
        rows.append({"Variable": cat,
                     **{name: cell(flags[cat], sub) for name, sub in groups}})

    none_recorded = services.eq("")

    # A service that matches no category is invisible in a non-exclusive
    # layout: the patient appears in no category row and is not "no service
    # recorded" either, so they drop out of the table silently. "Critical Care"
    # did exactly that for 35 patients under the published mapping.
    unmapped = ~none_recorded
    for f in flags.values():
        unmapped = unmapped & ~f
    n_unmapped = int(unmapped.sum())
    if n_unmapped:
        offenders = (services[unmapped].value_counts().head(10).to_dict())
        print(f"[Population] WARNING: {n_unmapped} patient(s) have an admitting "
              f"service that matches no category, so they appear in no row: "
              f"{offenders}")
        print("[Population] Add the service to ADMITTING_SERVICE_MAP or the "
              "block will not account for every patient.")

    for label, series, note in [
        ("Unknown (residual, as submitted)", None, "residual"),
        ("No service recorded (actual)", none_recorded, "actual"),
        ("Service recorded but unmapped", unmapped, "actual"),
        ("Counted in more than one category", None, "overlap"),
    ]:
        row = {"Variable": label}
        for name, sub in groups:
            sub_idx = slice(None) if isinstance(sub, slice) else sub
            denom = int(len(services[sub_idx]))
            if note == "residual":
                cat_sum = sum(int(flags[c][sub_idx].sum())
                              for c in mapping)
                n = denom - cat_sum
            elif note == "actual":
                n = int(series[sub_idx].sum())
            else:
                counts = sum(flags[c][sub_idx].astype(int)
                             for c in mapping)
                n = int((counts > 1).sum())
            row[name] = f"{n} ({n / denom * 100:.1f}%)" if denom else "—"
        rows.append(row)

    table = pd.DataFrame(rows)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir,
                            filename or "table3_admitting_service.csv")
        table.to_csv(path, index=False)
        print(f"[Population] admitting-service block -> {path}")
    return table


def admission_service_values(features_df, output_dir=None,
                             col="index_vars:admission_services"):
    """Value counts for the raw admitting-service string.

    The submitted Table 3 carries a mutually exclusive "Primary Admitting
    Service" block summing to n, but the ETL only derives non-exclusive
    substring flags, so that block cannot be reproduced without knowing how a
    single service was chosen. Dumping the raw strings is what makes it
    possible to work out the rule instead of guessing at it.
    """
    if col not in features_df.columns:
        print(f"[Population] {col} absent; cannot audit admitting services")
        return None
    counts = (features_df[col].fillna("(missing)").value_counts()
              .rename_axis("admission_services").reset_index(name="n_patients"))
    counts["pct"] = (counts["n_patients"] / len(features_df) * 100).round(2)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "admission_services_values.csv")
        counts.to_csv(path, index=False)
        print(f"[Population] {len(counts)} distinct admitting-service strings "
              f"-> {path}")
    return counts


def build_population_table(features_df, group_col="ckd_stage45",
                           group_labels=("Did not progress", "Progressed"),
                           output_dir=None, filename="table3_population.csv"):
    """Descriptive table overall and stratified by `group_col`.

    Continuous variables as mean (SD), categorical as n (%), percentages within
    column -- matching the submitted Table 3 so the two can be compared.
    """
    df = features_df.copy()
    if group_col not in df.columns:
        raise KeyError(f"{group_col!r} not in features_df")

    grouping = df[group_col].astype(bool)
    groups = [("All", df),
              (group_labels[0], df[~grouping]),
              (group_labels[1], df[grouping])]

    rows = [{"Variable": "n", **{name: f"{len(sub)}" for name, sub in groups}}]

    wanted = ([c for c, _ in TABLE3_CONTINUOUS] + [c for c, _ in TABLE3_BINARY]
              + [c for c, _ in TABLE3_CATEGORICAL])
    absent = [c for c in wanted if c not in df.columns]
    # A union row survives a missing input (ami is absent by design), so it is
    # only a problem when every input of a group is gone.
    absent += [c for label, cols in TABLE3_ANY_OF
               if not any(c in df.columns for c in cols) for c in cols]
    if absent:
        print(f"[Population] WARNING: {len(absent)} Table 3 column(s) absent "
              f"and therefore omitted: {absent}")
        print("[Population] A row missing here silently leaves the manuscript "
              "carrying its previous value. Fix the name or drop the entry.")

    for col, label in TABLE3_CONTINUOUS:
        if col not in df.columns:
            continue
        row = {"Variable": label}
        for name, sub in groups:
            values = pd.to_numeric(sub[col], errors="coerce").dropna()
            row[name] = (f"{values.mean():.2f} ({values.std(ddof=1):.2f})"
                         if len(values) else "—")
        rows.append(row)

    for col, label in TABLE3_BINARY:
        if col not in df.columns:
            continue
        row = {"Variable": label}
        for name, sub in groups:
            values = pd.to_numeric(sub[col], errors="coerce")
            n_pos = int(np.nansum(values.to_numpy() > 0))
            denom = int(values.notna().sum())
            row[name] = (f"{n_pos} ({n_pos / denom * 100:.1f}%)" if denom else "—")
        rows.append(row)

    for label, cols in TABLE3_ANY_OF:
        present_cols = [c for c in cols if c in df.columns]
        if not present_cols:
            continue
        row = {"Variable": label}
        for name, sub in groups:
            flags = sub[present_cols].apply(pd.to_numeric, errors="coerce")
            n_pos = int((flags.fillna(0) > 0).any(axis=1).sum())
            row[name] = f"{n_pos} ({n_pos / len(sub) * 100:.1f}%)" if len(sub) else "—"
        rows.append(row)

    for col, label in TABLE3_CATEGORICAL:
        if col not in df.columns:
            continue
        rows.append({"Variable": label, **{name: "" for name, _ in groups}})
        # An ordered Categorical (e.g. the age bands) carries its own order;
        # sorting those by string puts "< 50" last.
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            levels = [lv for lv in df[col].cat.categories
                      if (df[col] == lv).any()]
        else:
            levels = sorted(df[col].dropna().unique(), key=str)
        for level in levels:
            row = {"Variable": f"    {level}"}
            for name, sub in groups:
                n_level = int((sub[col] == level).sum())
                row[name] = f"{n_level} ({n_level / len(sub) * 100:.1f}%)" if len(sub) else "—"
            rows.append(row)

    table = pd.DataFrame(rows)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, filename)
        table.to_csv(path, index=False)
        print(f"[Population] Table 3 -> {path}")

    return table


# ---------------------------------------------------------------------------
# Missing data (TRIPOD+AI item 11)
# ---------------------------------------------------------------------------

def missingness_report(features_df, feature_columns, output_dir=None,
                       top_n=40, stem=""):
    """Per-variable missingness, with the distribution summarised.

    Also reports missingness stratified by outcome: a variable missing
    differentially by outcome is informative missingness, which a model can
    exploit in a way that will not transfer to deployment.
    """
    present = [c for c in feature_columns if c in features_df.columns]
    sub = features_df[present]

    overall = sub.isna().mean()
    by_outcome = None
    if "ckd_stage45" in features_df.columns:
        mask = features_df["ckd_stage45"].astype(bool)
        by_outcome = pd.DataFrame({
            "missing_progressed": sub[mask].isna().mean(),
            "missing_non_progressed": sub[~mask].isna().mean(),
        })
        by_outcome["difference"] = (by_outcome["missing_progressed"]
                                    - by_outcome["missing_non_progressed"])

    table = pd.DataFrame({"variable": overall.index, "missing_fraction": overall.values})
    if by_outcome is not None:
        table = table.merge(by_outcome.reset_index().rename(columns={"index": "variable"}),
                            on="variable", how="left")
    table = table.sort_values("missing_fraction", ascending=False).reset_index(drop=True)

    summary = {
        "n_variables": int(len(present)),
        "median_missing": float(overall.median()),
        "mean_missing": float(overall.mean()),
        "n_complete": int((overall == 0).sum()),
        "n_over_10pct": int((overall > 0.10).sum()),
        "n_over_50pct": int((overall > 0.50).sum()),
        "n_over_90pct": int((overall > 0.90).sum()),
    }
    if by_outcome is not None:
        differential = by_outcome["difference"].abs().sort_values(ascending=False)
        summary["n_differential_over_10pct"] = int((differential > 0.10).sum())
        summary["most_differential"] = [
            {"variable": v, "difference": float(by_outcome.loc[v, "difference"])}
            for v in differential.head(10).index
        ]

    print(f"\n[Missingness] {summary['n_variables']} candidate variables")
    print(f"  median missing        : {summary['median_missing'] * 100:.1f}%")
    print(f"  complete (0% missing) : {summary['n_complete']}")
    print(f"  >10% missing          : {summary['n_over_10pct']}")
    print(f"  >50% missing          : {summary['n_over_50pct']}")
    print(f"  >90% missing          : {summary['n_over_90pct']}")
    if by_outcome is not None:
        print(f"  differentially missing by outcome (>10pp): "
              f"{summary.get('n_differential_over_10pct', 0)}")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        suffix = f"_{stem}" if stem else ""
        table.head(top_n).to_csv(
            os.path.join(output_dir, f"missingness_top{suffix}.csv"), index=False)
        table.to_csv(
            os.path.join(output_dir, f"missingness_all{suffix}.csv"), index=False)
        with open(os.path.join(output_dir,
                               f"missingness_summary{suffix}.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[Missingness] -> {output_dir}")

    return table, summary


# ---------------------------------------------------------------------------
# Sample size adequacy
# ---------------------------------------------------------------------------

def riley_minimum_sample_size(n_predictors, prevalence, expected_r2_cs=None,
                              target_shrinkage=0.9, max_mape=0.05):
    """Minimum sample size for a binary prediction model (Riley et al. 2019).

    Three criteria; the requirement is the largest.
      1. shrinkage of no more than 10% of the model's predictor effects;
      2. small optimism in the apparent Nagelkerke R-squared (<= 0.05);
      3. precise estimation of the overall risk (MAPE <= 0.05).

    `expected_r2_cs` is the anticipated Cox-Snell R-squared. Absent a value, a
    conservative default takes 15% of the maximum attainable Cox-Snell
    R-squared for the given prevalence, which is the usual pragmatic choice
    when no prior model is available.
    """
    p = float(prevalence)
    P = int(n_predictors)

    # Degenerate prevalence has no defined requirement; say so rather than
    # returning a NaN that propagates into round() downstream.
    if not (0 < p < 1) or P < 1:
        return {
            "n_predictors": P, "prevalence": p,
            "max_r2_cs": np.nan, "assumed_r2_cs": np.nan,
            "n_criterion1_shrinkage": np.nan,
            "n_criterion2_optimism": np.nan,
            "n_criterion3_risk_precision": np.nan,
            "n_required": np.nan, "events_required": np.nan,
            "epv_required": np.nan,
            "note": ("prevalence must be strictly between 0 and 1 and there must "
                     "be at least one predictor"),
        }

    # Maximum attainable Cox-Snell R-squared at this prevalence
    ln_lnull = p * np.log(p) + (1 - p) * np.log(1 - p)
    max_r2_cs = 1 - np.exp(2 * ln_lnull)

    r2_cs = float(expected_r2_cs) if expected_r2_cs is not None else 0.15 * max_r2_cs

    # Criterion 1: shrinkage
    n1 = P / ((target_shrinkage - 1) * np.log(1 - r2_cs / target_shrinkage))

    # Criterion 2: small optimism in R-squared
    shrinkage_2 = r2_cs / (r2_cs + 0.05 * max_r2_cs)
    n2 = P / ((shrinkage_2 - 1) * np.log(1 - r2_cs / shrinkage_2))

    # Criterion 3: precise risk estimate
    n3 = (1.96 / max_mape) ** 2 * p * (1 - p)

    required = float(max(n1, n2, n3))
    return {
        "n_predictors": P,
        "prevalence": p,
        "max_r2_cs": float(max_r2_cs),
        "assumed_r2_cs": float(r2_cs),
        "n_criterion1_shrinkage": float(n1),
        "n_criterion2_optimism": float(n2),
        "n_criterion3_risk_precision": float(n3),
        "n_required": required,
        "events_required": float(required * p),
        "epv_required": float(required * p / P) if P else np.nan,
    }


def sample_size_report(n_patients, n_events, feature_counts, output_dir=None):
    """Events per variable and the Riley requirement, per feature-set size."""
    prevalence = n_events / n_patients
    rows = []
    for n_features in feature_counts:
        riley = riley_minimum_sample_size(n_features, prevalence)
        required = riley["n_required"]
        finite = bool(np.isfinite(required)) and required > 0
        rows.append({
            "n_candidate_predictors": n_features,
            "n_patients_available": n_patients,
            "n_events_available": n_events,
            "events_per_variable": (n_events / n_features) if n_features else np.nan,
            "riley_n_required": (round(required) if finite else np.nan),
            "riley_events_required": (round(riley["events_required"]) if finite else np.nan),
            "ratio_available_to_required": (n_patients / required) if finite else np.nan,
            "adequate": (bool(n_patients >= required) if finite else False),
        })

    table = pd.DataFrame(rows)

    print(f"\n[SampleSize] n = {n_patients:,}, events = {n_events:,} "
          f"({prevalence * 100:.1f}%)")
    if not (0 < prevalence < 1):
        print("  Prevalence is degenerate (no events, or all events); the Riley "
              "requirement is undefined.")
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            table.to_csv(os.path.join(output_dir, "sample_size_adequacy.csv"), index=False)
        return table

    print(f"  {'predictors':>10s} {'EPV':>7s} {'Riley n':>10s} "
          f"{'available/required':>20s}  adequate")
    for _, r in table.iterrows():
        riley_n = ("{:>10d}".format(int(r["riley_n_required"]))
                   if np.isfinite(r["riley_n_required"]) else "{:>10s}".format("—"))
        ratio = ("{:>20.2f}".format(r["ratio_available_to_required"])
                 if np.isfinite(r["ratio_available_to_required"]) else "{:>20s}".format("—"))
        print(f"  {int(r['n_candidate_predictors']):>10d} "
              f"{r['events_per_variable']:>7.2f} {riley_n} {ratio}  "
              f"{'yes' if r['adequate'] else 'NO'}")

    if not table["adequate"].all():
        print("\n  At least one feature-set size exceeds what this sample supports.")
        print("  Worth stating plainly: it strengthens rather than weakens the")
        print("  manuscript's argument, since a feature set the data cannot support")
        print("  is a principled reason to expect no gain from expanding it.")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "sample_size_adequacy.csv")
        table.to_csv(path, index=False)
        print(f"[SampleSize] -> {path}")

    return table


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_population_analyses(data, output_dir, feature_counts=(1, 6, 11, 100, 300),
                            label="", cohort_tables=True):
    """Table 3, missingness and sample-size adequacy.

    Table 3 and the sample-size table describe the cohort, so they are produced
    once per run. Missingness describes a *feature set*, so it is produced once
    per experiment and written to its own file: computing it from whichever
    experiment happens to run first reports the missingness of that experiment's
    inputs, which for `logreg_james_score` is a single column.
    """
    banner = "POPULATION, MISSINGNESS AND SAMPLE SIZE" if cohort_tables \
        else f"MISSINGNESS ({label or 'unlabelled'})"
    print(f"\n{'=' * 70}\n{banner}\n{'=' * 70}")
    features_df = data["features_df"]
    # Table 3 describes the cohort, so it uses the pre-encoding frame; the
    # encoded one is experiment-specific and loses categorical columns.
    cohort_df = data.get("cohort_df", features_df)

    out = {}
    if cohort_tables:
        out["table3"] = build_population_table(cohort_df, output_dir=output_dir)
        out["admission_services"] = admission_service_values(
            cohort_df, output_dir=output_dir)
        out["service_block"] = admitting_service_block(
            cohort_df, output_dir=output_dir)
        out["service_block_as_published"] = admitting_service_block(
            cohort_df, output_dir=output_dir,
            mapping=ADMITTING_SERVICE_MAP_AS_PUBLISHED,
            filename="table3_admitting_service_as_published.csv")
        out["sample_size"] = sample_size_report(
            n_patients=int(len(cohort_df)),
            n_events=int(np.asarray(data["labels"]).sum()),
            feature_counts=feature_counts,
            output_dir=output_dir)

    missing_table, missing_summary = missingness_report(
        features_df, list(data["feature_names"]), output_dir=output_dir,
        stem=label)
    out["missingness"] = missing_table
    out["missingness_summary"] = missing_summary
    return out


def promote_largest_missingness(output_dir):
    """Copy the widest per-experiment missingness table to the plain filename.

    The manuscript quotes missingness over the *candidate* feature set, so the
    unsuffixed file must be the widest one, not an arbitrary experiment's.
    """
    import glob
    import shutil

    best, best_rows = None, -1
    for path in glob.glob(os.path.join(output_dir, "missingness_all_*.csv")):
        try:
            rows = sum(1 for _ in open(path)) - 1
        except OSError:
            continue
        if rows > best_rows:
            best, best_rows = path, rows
    if best is None:
        return None

    stem = os.path.basename(best)[len("missingness_all_"):-len(".csv")]
    for kind in ("all", "top"):
        src = os.path.join(output_dir, f"missingness_{kind}_{stem}.csv")
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(output_dir,
                                              f"missingness_{kind}.csv"))
    src = os.path.join(output_dir, f"missingness_summary_{stem}.json")
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(output_dir, "missingness_summary.json"))
    print(f"[Missingness] widest feature set is '{stem}' ({best_rows} variables); "
          f"copied to missingness_all.csv / missingness_top.csv")
    return stem
