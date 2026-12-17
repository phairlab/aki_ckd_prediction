#!/usr/bin/env python3
"""
AKI-CKD prediction pipeline — main entry point.

Typical use
-----------
    # Inventory the raw data first (answers the follow-up-labs question)
    python src/probe_server_data.py --server

    # Everything, tuned, across 4 GPUs
    python run_pipeline.py --server --etl --gpus 0,1,2,3 --tuning full

    # Fast local check that the plumbing works
    python run_pipeline.py --nonsense --tuning smoke --gpus cpu

    # Re-run only the post-hoc analyses on existing fold results
    python run_pipeline.py --server --analyses-only

Stages
------
  etl        raw CSVs -> features.csv, with lab entity normalization
  train      nested cross-validation for each experiment
  analyses   population/missingness/sample size, competing risk,
             ascertainment, threshold sweep, equivalence testing

Evaluation (AUROC, calibration, decision curves, risk distributions, bootstrap
CIs, Nadeau-Bengio comparisons) and net reclassification are produced by the
lancet-digital-health-eval-suite, not here. `--emit-eval-commands` writes the
exact invocations against the directories this run produced.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# OpenMP guard -- must run before ANY third-party import
# ---------------------------------------------------------------------------
# torch bundles its own OpenMP runtime. A process that has imported torch and
# then runs multithreaded XGBoost segfaults immediately and silently (exit 139,
# no Python traceback). KMP_DUPLICATE_LIB_OK does not help; only single-threaded
# OpenMP does.
#
# The pipeline normally keeps them apart by process: XGBoost folds run in
# workers that never import torch, transformer folds import torch and never
# touch XGBoost. --sequential collapses that isolation into one process, so
# OpenMP is pinned to one thread there. It is slower, which is the correct
# trade for a debugging mode.
import os as _os
import sys as _sys

if "--sequential" in _sys.argv:
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        _os.environ.setdefault(_var, "1")

# ---------------------------------------------------------------------------
# Interpreter guard -- must also run before ANY third-party import
# ---------------------------------------------------------------------------
# The server venv was built on top of another project's venv, and when that
# project was deleted the interpreter symlink was left dangling. `activate`
# still set VIRTUAL_ENV and still changed the prompt, but `python3` fell
# through PATH to /usr/bin/python3, and the run died fifty lines into an
# import chain complaining that numpy had no attribute 'bool'. Nothing in
# that message points at the interpreter.
#
# An active VIRTUAL_ENV is not evidence that the venv's interpreter is the one
# running. Check the interpreter itself, and say so plainly.
#
# Set AKI_ALLOW_SYSTEM_PYTHON=1 to bypass.

def _check_interpreter():
    if _os.environ.get("AKI_ALLOW_SYSTEM_PYTHON"):
        return

    venv = _os.environ.get("VIRTUAL_ENV")
    in_venv = _sys.prefix != getattr(_sys, "base_prefix", _sys.prefix)

    # A venv that is merely declared, not entered, is the failure this guard
    # exists for, so name it specifically.
    if not in_venv:
        _sys.stderr.write("\n" + "!" * 72 + "\n")
        _sys.stderr.write(
            "Refusing to run: this is not the project's virtual environment.\n\n")
        _sys.stderr.write("  interpreter : %s\n" % _sys.executable)
        _sys.stderr.write("  sys.prefix  : %s\n" % _sys.prefix)
        _sys.stderr.write("  VIRTUAL_ENV : %s\n" % (venv or "(unset)"))
        if venv:
            candidate = _os.path.join(venv, "bin", "python3")
            _sys.stderr.write(
                "\nVIRTUAL_ENV is set, so a venv was activated, but the\n"
                "interpreter running is not its own. Invoke it directly:\n"
                "  %s run_pipeline.py ...\n" % candidate)
            if not _os.path.exists(candidate):
                _sys.stderr.write(
                    "\nThat path does not exist. The venv's interpreter symlink\n"
                    "is broken; repoint bin/python at a real interpreter and fix\n"
                    "'home' in pyvenv.cfg.\n")
        else:
            _sys.stderr.write("\nActivate the project venv first.\n")
        _sys.stderr.write(
            "\nSet AKI_ALLOW_SYSTEM_PYTHON=1 to override.\n")
        _sys.stderr.write("!" * 72 + "\n\n")
        raise SystemExit(2)

    # Inside a venv but with the distro's packages still reachable. Legitimate
    # when the venv was built with --system-site-packages, and a version-mixing
    # hazard otherwise, so warn rather than refuse.
    mixed = [d for d in _sys.path if "dist-packages" in d]
    if mixed:
        _sys.stderr.write(
            "WARNING: system site-packages are on sys.path alongside the venv, "
            "so imports may mix versions:\n")
        for d in mixed:
            _sys.stderr.write("  %s\n" % d)
        _sys.stderr.write(
            "  (unset PYTHONPATH, or rebuild the venv without "
            "--system-site-packages)\n\n")


_check_interpreter()


import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.plot_style import setup_global_style


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="AKI-CKD prediction pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    source = p.add_mutually_exclusive_group()
    source.add_argument("--smoke", action="store_true",
                        help="Use the coherent synthetic dataset from "
                             "src/make_smoke_data.py. Exercises the whole "
                             "pipeline end to end; results go to a separate tree.")
    source.add_argument("--nonsense", action="store_true",
                        help="Use the legacy column-shuffled data (join key is "
                             "destroyed; prefer --smoke)")
    source.add_argument("--server", action="store_true",
                        help="Use the real data on the secure server")

    p.add_argument("--etl", action="store_true",
                   help="Rebuild features.csv from the raw extracts first")
    p.add_argument("--etl-only", action="store_true",
                   help="Run the ETL and stop. Use this to review "
                        "reports/lab_normalization_audit.csv before committing "
                        "to a long training run.")

    p.add_argument("--experiments", nargs="+", default=None,
                   help="Run only these experiments (names from config.ALL_EXPERIMENTS)")
    p.add_argument("--experiments-set", default="primary",
                   choices=sorted(config.EXPERIMENT_SETS),
                   help="Named group of experiments to run (default: primary)")

    p.add_argument("--tuning", default=config.DEFAULT_TUNING_PROFILE,
                   choices=sorted(config.TUNING_PROFILES) + ["off"],
                   help="Hyperparameter search budget per outer fold "
                        "(default: %(default)s). 'off' reproduces the "
                        "originally submitted untuned configuration.")

    p.add_argument("--gpus", default="auto",
                   help="Devices for fold-level parallelism: 'auto', 'cpu', "
                        "or a comma-separated list such as 0,1,2,3. Repeat an "
                        "index to place two workers on one GPU.")
    p.add_argument("--sequential", action="store_true",
                   help="Run folds in-process. Slower, but tracebacks and pdb work.")

    p.add_argument("--target", choices=["ckd", "ckdordeath"], default=None,
                   help="Override the outcome for all experiments")
    p.add_argument("--skip-shap", action="store_true",
                   help="Skip out-of-fold SHAP (the slowest per-fold step)")
    p.add_argument("--run-label", default=None,
                   help="Subdirectory separating this run's results and reports "
                        "from other runs. Defaults to the tuning profile, so "
                        "--tuning fast and --tuning deep never overwrite each "
                        "other. Use 'none' to write to the unlabelled root.")
    p.add_argument("--no-cache", action="store_true",
                   help="Recompute the scored cohort for every experiment "
                        "instead of caching it between them")
    p.add_argument("--refresh-cache", action="store_true",
                   help="Delete any cached cohort first, then recompute and "
                        "cache it once")
    p.add_argument("--albuminuria-upcr", action="store_true",
                   help="NOT FOR THE RESUBMISSION. Allows urine "
                        "protein:creatinine as a last-resort albuminuria "
                        "measurement, which departs from the published James "
                        "score definition (ACR or dipstick only) and "
                        "contradicts the manuscript's own argument that the "
                        "score needs no imputation pipeline. Dormant insurance "
                        "in case a reviewer asks; see config.py. Writes to "
                        "separate '<name>_upcr' directories.")

    p.add_argument("--population-only", action="store_true",
                   help="Build the scored cohort and write Table 3, the "
                        "missingness tables and the sample-size table, then "
                        "stop. No training, no evaluation. Use this when only "
                        "the cohort description has changed")
    p.add_argument("--analyses-only", action="store_true",
                   help="Skip training; run the post-hoc analyses on existing results")
    p.add_argument("--skip-analyses", action="store_true",
                   help="Train only; do not run the post-hoc analyses")
    p.add_argument("--emit-eval-commands", action="store_true", default=True,
                   help="Write the evaluation-suite invocations for this run")
    p.add_argument("--eval-suite-dir", default="../lancet-digital-health-eval-suite",
                   help="Path to the evaluation suite, for the emitted commands")

    p.add_argument("--bootstrap", type=int, default=config.N_BOOTSTRAP,
                   help="Bootstrap resamples in the threshold sweep (default: %(default)s)")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def run_etl_stage():
    from src.etl import run_etl
    print(f"\n{'=' * 70}\nETL\n{'=' * 70}")
    if config.USE_NONSENSE_DATA:
        print("[ETL] The legacy nonsense data ships with a prebuilt features.csv "
              "and has no raw extracts; skipping.")
        return
    run_etl()


def run_training_stage(args, devices):
    """Nested CV for each selected experiment. Returns {name: results_dir}."""
    from src.data_preprocessing import preprocess_data
    from src.cross_validation import run_cross_validation
    from src.analysis.population_table import (run_population_analyses,
                                                promote_largest_missingness)

    names = args.experiments or config.EXPERIMENT_SETS[args.experiments_set]
    names = [config.resolve_experiment_name(n) for n in names]

    unknown = [n for n in names if n not in config.ALL_EXPERIMENTS]
    if unknown:
        raise SystemExit(f"Unknown experiment(s): {unknown}\n"
                         f"Available: {sorted(config.ALL_EXPERIMENTS)}")

    print(f"\n{'=' * 70}")
    print(f"TRAINING — {len(names)} experiment(s), tuning profile '{args.tuning}'")
    print(f"{'=' * 70}")
    for n in names:
        print(f"  - {n}")

    experiment_dirs = {}
    population_done = False

    risky = [n for n in names
             if config.ALL_EXPERIMENTS[n].model_type == "transformer"
             and config.ALL_EXPERIMENTS[n].feature_selection_method == "rfe"]
    if risky:
        print(f"\n  WARNING: {risky} use RFE, whose estimator is XGBoost, inside a "
              f"transformer\n  worker that also imports torch. On some installs that "
              f"combination segfaults\n  (see src/parallel.py). Prefer "
              f"feature_selection_method='selectkbest' for transformers.")

    for name in names:
        exp = config.ALL_EXPERIMENTS[name]
        exp = config.apply_tuning_profile(exp, args.tuning)

        from dataclasses import replace
        if args.albuminuria_upcr:
            # Distinct name so the sensitivity arm lands in its own result
            # directory and can never be pooled with the primary analysis.
            exp = replace(exp, name=f"{exp.name}_upcr")
        if args.target:
            exp = replace(exp, target=args.target)
        if args.skip_shap:
            exp = replace(exp, perform_shap=False)

        data = preprocess_data(exp)

        # Table 3 and the sample-size table depend only on the cohort, so they
        # are produced once. Missingness depends on the experiment's feature
        # set, so it is produced for every experiment: taking it from whichever
        # ran first reported the missingness of a single column.
        run_population_analyses(data, config.get_reports_dir(), label=name,
                                cohort_tables=not population_done)
        if not population_done:
            data["cohort_log"].save(config.get_reports_dir())
            population_done = True

        experiment_dirs[name] = run_cross_validation(
            exp, data, devices=devices, sequential=args.sequential)

    # The manuscript quotes missingness over the candidate feature set, so the
    # unsuffixed file must be the widest one produced by this run.
    promote_largest_missingness(config.get_reports_dir())

    return experiment_dirs


def run_population_only_stage(args):
    """Table 3, missingness and sample size, without training anything.

    These describe the cohort and the candidate feature set, so they do not
    depend on any fitted model. Missingness is computed from the widest feature
    set, which is what the manuscript quotes.
    """
    from dataclasses import replace
    from src.data_preprocessing import preprocess_data
    from src.analysis.population_table import (run_population_analyses,
                                               promote_largest_missingness)

    name = config.resolve_experiment_name("xgb_expanded")
    exp = config.ALL_EXPERIMENTS[name]
    if args.target:
        exp = replace(exp, target=args.target)

    reports = config.get_reports_dir()
    data = preprocess_data(exp)
    run_population_analyses(data, reports, label=name, cohort_tables=True)
    data["cohort_log"].save(reports)
    promote_largest_missingness(reports)

    print(f"\n{'#' * 70}")
    print("# --population-only: nothing was trained.")
    print("#")
    print(f"#   {os.path.join(reports, 'table3_population.csv')}")
    print(f"#   {os.path.join(reports, 'cohort_flow.csv')}")
    print(f"#   {os.path.join(reports, 'missingness_all.csv')}")
    print(f"#   {os.path.join(reports, 'sample_size_adequacy.csv')}")
    print(f"{'#' * 70}\n")


def write_ordering_file(experiment_dirs):
    """Write the experiment-name -> plot-label ordering for this run.

    Written ONCE, before anything consumes it, and every consumer is handed the
    same absolute path: the evaluation script, the NRI call and the NRI
    threshold sweep. Result directories carry a timestamp in their name, so an
    ordering file from a previous run names directories that no longer exist,
    and the evaluation suite refuses the run rather than silently evaluating the
    wrong thing.

    Never hand-edit this file, and never point the suite at its own
    `example_ordering.json` -- that one is a template pinned to whatever run its
    author last made.
    """
    reports = config.get_reports_dir()
    os.makedirs(reports, exist_ok=True)

    # A missing label falls back to the bare experiment name, which then
    # travels into figure legends and table rows. Say so loudly rather than
    # letting "logreg_expanded" appear in a published figure.
    unlabelled = [n for n in experiment_dirs if n not in config.EXPERIMENT_LABELS]
    if unlabelled:
        print("\n*** WARNING: no EXPERIMENT_LABELS entry for: %s"
              % ", ".join(sorted(unlabelled)))
        print("*** The raw experiment name will be used in every plot and "
              "table. Add a label in config.py and re-run.\n")

    # Presentation order, not run order. find_experiment_dirs walks a sorted
    # listing, so this dict arrives ordered by timestamp: logreg_expanded
    # finished hours after the other two expanded models and so came last in
    # every legend and table, while logistic regression led the other two
    # groups. EXPERIMENT_LABELS is declared in the order the manuscript
    # presents them, so follow that, and put anything unlabelled at the end
    # rather than dropping it.
    rank = {name: i for i, name in enumerate(config.EXPERIMENT_LABELS)}
    ordered = sorted(experiment_dirs,
                     key=lambda n: (rank.get(n, len(rank)), n))
    ordering = {os.path.basename(experiment_dirs[name]):
                config.EXPERIMENT_LABELS.get(name, name)
                for name in ordered}
    path = os.path.join(reports, "ordering.json")
    with open(path, "w") as f:
        json.dump(ordering, f, indent=4)

    print(f"\n[Ordering] {len(ordering)} experiment(s) -> {path}")
    for directory, label in ordering.items():
        print(f"    {label:<44s} {directory}")
    return os.path.abspath(path)


def run_analyses_stage(args, experiment_dirs, ordering_path):
    """Every post-hoc analysis that reads the fold predictions."""
    from src.analysis import predictions as pred_mod
    from src.analysis.competing_risk import run_competing_risk_analysis
    from src.analysis.ascertainment import run_ascertainment_analysis
    from src.analysis.ascertainment_bias import run_ascertainment_bias_analysis
    from src.analysis.threshold_sweep import run_threshold_sweep, emit_nri_sweep_commands
    from src.analysis.equivalence import run_equivalence_analysis
    from src.data_preprocessing import preprocess_data

    reports = config.get_reports_dir()
    os.makedirs(reports, exist_ok=True)

    # Keep this repository's recalibration identical to the evaluation suite's.
    pred_mod.verify_against_eval_suite()

    print(f"\n{'=' * 70}\nLOADING POOLED OUT-OF-FOLD PREDICTIONS\n{'=' * 70}")
    experiment_predictions = pred_mod.load_many(experiment_dirs, recalibrate=True)
    if not experiment_predictions:
        print("No experiment predictions found; nothing to analyse.")
        return

    for name, df in experiment_predictions.items():
        print(f"  {name:<28s} {len(df):>6,} patients, "
              f"{int(df['y_true'].sum()):>4} events")

    # Cohort frame for the analyses that need patient characteristics.
    #
    # Deliberately built from a james_score configuration rather than from
    # whichever experiment happens to be first: the expanded feature set
    # one-hot encodes `highest_stage` and `albuminuria_status_raw` away, and the
    # tested-vs-untested comparison needs them as categoricals.
    cohort_config = config.EXPERIMENTS["logreg_james_score"]
    features_df = preprocess_data(cohort_config, verbose=False)["features_df"]

    run_competing_risk_analysis(
        experiment_predictions, features_df,
        output_dir=os.path.join(reports, "competing_risk"),
        threshold=config.PRIMARY_THRESHOLD)

    run_ascertainment_analysis(
        experiment_predictions, features_df,
        followup_labs_path=config.get_followup_labs_path(),
        output_dir=os.path.join(reports, "ascertainment"),
        threshold=config.PRIMARY_THRESHOLD)

    # Runs whether or not a follow-up extract exists. When one does, the
    # descriptive comparison above is the direct answer and this bounds it;
    # when one does not, this is the answer.
    run_ascertainment_bias_analysis(
        experiment_predictions, features_df,
        output_dir=os.path.join(reports, "ascertainment"),
        threshold=config.PRIMARY_THRESHOLD)

    run_threshold_sweep(
        experiment_predictions, config.THRESHOLD_SWEEP,
        output_dir=os.path.join(reports, "threshold_sweep"),
        n_boot=args.bootstrap, ci_level=config.CI_LEVEL,
        labels=config.EXPERIMENT_LABELS)

    baseline = (config.NRI_BASELINE if config.NRI_BASELINE in experiment_dirs
                else next(iter(experiment_dirs)))
    try:
        run_equivalence_analysis(
            experiment_dirs, baseline,
            output_dir=os.path.join(reports, "equivalence"),
            margin=config.EQUIVALENCE_MARGIN_AUROC,
            metric="roc_auc", ci_level=config.CI_LEVEL,
            labels=config.EXPERIMENT_LABELS)
    except (KeyError, FileNotFoundError) as exc:
        print(f"[Equivalence] Skipped: {exc}")

    emit_nri_sweep_commands(
        experiment_dirs, baseline, config.THRESHOLD_SWEEP,
        output_dir=os.path.join(reports, "threshold_sweep"),
        ordering_file=ordering_path,
        eval_suite_dir=args.eval_suite_dir)


# ---------------------------------------------------------------------------
# Handoff to the evaluation suite
# ---------------------------------------------------------------------------

def _generator_commit():
    """Short hash of the commit that generated a script, or 'unknown'."""
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:                                          # noqa: BLE001
        return "unknown"


def _require_optuna(tuning_profile):
    """Refuse to run a tuned pipeline without Optuna.

    src.tuning degrades to seeded random search when Optuna cannot be
    imported. That fallback is honest and seeded, but it is not what the
    manuscript's Methods describe, and because it was silent it produced
    three published logistic regression experiments by random search while
    every other experiment used TPE: the December reruns of
    logreg_james_score, logreg_james_raw and logreg_expanded all record
    search=random, n_pruned=0. Nothing on the server had Optuna installed
    and no one noticed. A tuned run now stops instead.
    """
    if tuning_profile == "off":
        return
    try:
        from src.tuning import HAS_OPTUNA
    except Exception as exc:                                   # noqa: BLE001
        raise SystemExit("Could not import src.tuning: %s" % exc)
    if not HAS_OPTUNA:
        raise SystemExit(
            "Optuna is not installed in this interpreter:\n"
            "    %s\n"
            "--tuning %s would silently fall back to seeded random search, "
            "which is not the TPE search the manuscript reports.\n"
            "Install it (see requirements.lock.txt), or pass --tuning off to "
            "reproduce the untuned submitted configuration on purpose."
            % (sys.executable, tuning_profile))


def _environment_record():
    """Everything outside the code that can change a result.

    The September and December runs of logreg_james_score had identical args,
    identical data (mean inner AUROC agreed to sixteen digits) and no commit
    between them touching the search, yet selected a different class_weight.
    Nothing in either run recorded which interpreter or which optuna produced
    it, so the question could not be settled from the artifacts. It can now.

    TRIPOD+AI item 20 asks for this regardless.
    """
    import platform
    import subprocess

    rec = {
        "started": datetime.now().isoformat(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "prefix": sys.prefix,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "random_seed": config.RANDOM_SEED,
        "xgboost_n_jobs": getattr(config, "XGBOOST_N_JOBS", None),
    }

    try:
        rec["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=config.PROJECT_ROOT,
            stderr=subprocess.DEVNULL).decode().strip()
        # --untracked-files=no: the flag means "the code differs from the
        # commit", not "there are stray files in the directory".
        rec["git_uncommitted_changes"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=config.PROJECT_ROOT, stderr=subprocess.DEVNULL).decode().strip())
    except Exception:                                          # noqa: BLE001
        rec["git_commit"] = "unknown"
        rec["git_uncommitted_changes"] = None

    # optuna's TPE suggestion sequence is seeded but not stable across
    # versions, so the version is part of the result, not a footnote.
    versions = {}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "matplotlib",
                "xgboost", "torch", "optuna", "shap"):
        try:
            versions[mod] = getattr(__import__(mod), "__version__", "unknown")
        except Exception:                                      # noqa: BLE001
            versions[mod] = None
    rec["versions"] = versions

    # Thread counts change floating-point summation order, which is how a
    # tuning search ends up on a different trajectory (see config.XGBOOST_N_JOBS).
    rec["env"] = {var: os.environ.get(var) for var in
                  ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                   "CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED", "VIRTUAL_ENV")}

    features = config.get_features_path()
    if features and os.path.exists(features):
        stat = os.stat(features)
        rec["features_csv"] = {
            "path": features, "bytes": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        }
    else:
        rec["features_csv"] = {"path": features, "bytes": None, "modified": None}

    return rec


def write_environment_record(reports_dir):
    """Save the environment record next to the tables it produced."""
    rec = _environment_record()
    path = os.path.join(reports_dir, "run_environment.json")
    with open(path, "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    v = rec["versions"]
    print(f"# commit    : {rec['git_commit']}"
          + ("  (UNCOMMITTED CHANGES)" if rec["git_uncommitted_changes"] else ""))
    print(f"# python    : {rec['python']}  ({rec['prefix']})")
    print(f"# versions  : numpy {v.get('numpy')}, sklearn {v.get('sklearn')}, "
          f"xgboost {v.get('xgboost')}, torch {v.get('torch')}, "
          f"optuna {v.get('optuna')}")
    print(f"# seed      : {config.RANDOM_SEED}   "
          f"OMP_NUM_THREADS={rec['env'].get('OMP_NUM_THREADS')}")
    print(f"# recorded  : {path}")
    return rec


def _staleness_guard(commit):
    """Shell snippet warning that a generated script predates the checkout.

    Generated scripts are artifacts of a run, so `git pull` updates the
    generator but NOT a script already on disk. That caused a silent failure:
    an evaluation script written before the two-pass change looks identical at
    a glance and simply omits half the analysis.
    """
    lines = [
        'GENERATED_AT="%s"' % commit,
        'CURRENT=$(git -C "%s" rev-parse --short HEAD 2>/dev/null || echo unknown)'
        % config.PROJECT_ROOT,
        'if [[ "$GENERATED_AT" != "unknown" && "$CURRENT" != "unknown" '
        '&& "$GENERATED_AT" != "$CURRENT" ]]; then',
        '    echo "############################################################" >&2',
        '    echo "# WARNING: generated at $GENERATED_AT, checkout now $CURRENT." >&2',
        '    echo "# This is a GENERATED artifact -- git pull did not update it," >&2',
        '    echo "# so it may omit analyses added since. Regenerate with:" >&2',
        '    echo "#   python run_pipeline.py --server --analyses-only --tuning <label>" >&2',
        '    echo "# Continuing in 5s; Ctrl-C to stop." >&2',
        '    echo "############################################################" >&2',
        '    sleep 5',
        'fi',
    ]
    return "\n".join(lines)


def emit_eval_commands(experiment_dirs, args, ordering_path):
    """Write an ordering file and a runnable script for the evaluation suite."""
    reports = config.get_reports_dir()
    os.makedirs(reports, exist_ok=True)

    results_root = config.get_experiments_dir()
    baseline = config.NRI_BASELINE
    if baseline not in experiment_dirs:
        fallback = next(iter(experiment_dirs), None)
        print(f"\n  WARNING: the configured NRI baseline "
              f"{config.NRI_BASELINE!r} is not among this run's experiments "
              f"{sorted(experiment_dirs)}.")
        print(f"  Falling back to {fallback!r}. Table 5 would then be computed "
              f"against the WRONG baseline —")
        print(f"  re-run including {config.NRI_BASELINE!r}, or edit the "
              f"generated script before using it.\n")
        baseline = fallback
    baseline_dir = experiment_dirs.get(baseline, "")

    script = f"""#!/usr/bin/env bash
# Evaluation and reclassification for this run.
# Generated by run_pipeline.py on {datetime.now():%Y-%m-%d %H:%M}.
#
# Discrimination, calibration, decision curves, risk distributions, bootstrap
# CIs and the Nadeau-Bengio comparisons all come from the evaluation suite, and
# NRI comes from nri.py there -- this repository deliberately ships no second
# implementation of either.
set -euo pipefail

{_staleness_guard(_generator_commit())}

EVAL_SUITE="{args.eval_suite_dir}"
RESULTS="{os.path.abspath(results_root)}"
ORDERING="{ordering_path}"
REPORTS="{os.path.abspath(reports)}"

# The interpreter that ran the training, by absolute path, NOT bare `python`.
#
# A bare `python` resolves through PATH at the moment this script runs, which
# is not necessarily the environment the models were fitted in. That is how a
# run trained under the venv came to be evaluated under /usr/bin/python3 and
# died on numpy's removal of np.bool, fifty lines into an import chain that
# named neither the interpreter nor the venv. Pinning it here means the
# evaluation cannot drift away from the training that produced its inputs.
PY="{sys.executable}"
if [[ ! -x "$PY" ]]; then
    echo "The interpreter this script was generated with is gone:" >&2
    echo "    $PY" >&2
    echo "Regenerate the script with --analyses-only under the interpreter" >&2
    echo "you intend to evaluate with." >&2
    exit 1
fi

cd "$EVAL_SUITE"

# ---------------------------------------------------------------------------
# PASS 1 of 2: WITHOUT recalibration.
#
# Table 4 reports a calibration slope both before and after recalibration, and
# Table A2.1 is the entire pre-recalibration table -- neither can be filled
# from a recalibrated run. Figure A2.1 is the pre-recalibration calibration
# curve for the same reason.
#
# ldh_eval writes into --input_dir, so a second pass overwrites the first. The
# raw pass therefore runs FIRST and its outputs are copied aside, leaving the
# tree in the recalibrated state that everything downstream expects.
# ---------------------------------------------------------------------------
echo "=== Pass 1/2: pre-recalibration (Table A2.1, Figure A2.1) ==="
"$PY" ldh_eval.py \\
    --input_dir "$RESULTS" \\
    --recurse \\
    --threshold {config.PRIMARY_THRESHOLD} \\
    --bengio-correction \\
    --ordering "$ORDERING" \\
    --bootstrap {config.N_BOOTSTRAP} \\
    --ci-level {config.CI_LEVEL} \\
    --seed {config.RANDOM_SEED}

PRE="$REPORTS/pre_recalibration"
mkdir -p "$PRE"
cp -R "$RESULTS/overlay_results/." "$PRE/" 2>/dev/null || true
for d in "$RESULTS"/*_fold_results; do
    [ -d "$d" ] || continue
    n=$(basename "$d")
    mkdir -p "$PRE/$n"
    for f in bootstrap_ci.json aggregate_metrics.json; do
        [ -f "$d/$f" ] && cp "$d/$f" "$PRE/$n/"
    done
done
echo "  pre-recalibration outputs -> $PRE"

echo
echo "=== Pass 2/2: recalibrated (Tables 4/5, Figures 2-4, A2.2) ==="
"$PY" ldh_eval.py \\
    --input_dir "$RESULTS" \\
    --recurse \\
    --recalibrate \\
    --threshold {config.PRIMARY_THRESHOLD} \\
    --bengio-correction \\
    --ordering "$ORDERING" \\
    --bootstrap {config.N_BOOTSTRAP} \\
    --ci-level {config.CI_LEVEL} \\
    --seed {config.RANDOM_SEED}

echo "=== Net reclassification at the primary threshold (Table 5) ==="
"$PY" nri.py \\
    --baseline_dir "{os.path.abspath(baseline_dir)}" \\
    --ordering "$ORDERING" \\
    --threshold {config.PRIMARY_THRESHOLD} \\
    --recalibrate \\
    --bootstrap {config.N_BOOTSTRAP} \\
    --ci-level {config.CI_LEVEL} \\
    --seed {config.RANDOM_SEED} \\
    --output_csv "$REPORTS/nri_table5.csv"

echo "=== Equivalence on net reclassification (the manuscript's actual claim) ==="
cd - >/dev/null
"$PY" src/analysis/equivalence.py \\
    --nri-csv "$REPORTS/nri_table5.csv" \\
    --output-dir "$REPORTS/equivalence"

echo "=== Reclassification across the full threshold range (editor point 7b) ==="
# Run rather than merely suggested. nri_all_thresholds.csv is what separates a
# genuine reclassification difference from threshold-placement luck: with 286
# events, a handful of patients crossing 0.20 moves NRI by about 0.01, so a
# result that only exists at 0.20 is an artifact. Costs a few minutes.
SWEEP="$REPORTS/threshold_sweep/run_nri_threshold_sweep.sh"
if [[ -x "$SWEEP" || -f "$SWEEP" ]]; then
    bash "$SWEEP"
else
    echo "  (not generated — run the analyses stage first)"
fi

echo
echo "Key outputs:"
echo "  Table 4          $RESULTS/overlay_results/combined_metrics_formatted.tsv"
echo "  Table A2.2       $RESULTS/overlay_results/bengio_correction_auroc_pvals.csv"
echo "  Table 5          $REPORTS/nri_table5.csv"
echo "  equivalence      $REPORTS/equivalence/"
echo "  threshold sweep  $REPORTS/threshold_sweep/nri_by_threshold/nri_all_thresholds.csv"
echo "  Table A2.1       $REPORTS/pre_recalibration/combined_metrics_formatted.tsv"
"""
    path = os.path.join(reports, "run_evaluation.sh")
    with open(path, "w") as f:
        f.write(script)
    os.chmod(path, 0o755)

    print(f"[Eval] Run next       -> {path}")
    return path


# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    if args.smoke:
        config.USE_SMOKE_DATA, config.USE_NONSENSE_DATA = True, False
    elif args.nonsense:
        config.USE_SMOKE_DATA, config.USE_NONSENSE_DATA = False, True
    elif args.server:
        config.USE_SMOKE_DATA, config.USE_NONSENSE_DATA = False, False

    # Set BEFORE anything resolves a path. Defaults to the tuning profile so two
    # runs cannot silently overwrite each other's reports.
    if args.run_label is not None:
        config.RUN_LABEL = None if args.run_label.lower() == "none" else args.run_label
    elif args.etl_only:
        config.RUN_LABEL = None          # the ETL audit is not run-specific
    else:
        config.RUN_LABEL = args.tuning

    # Record the resolved reports directory so wrapper scripts do not have to
    # re-derive it. run_all.sh used to recompute it in a fresh interpreter that
    # never set RUN_LABEL, so it looked for run_evaluation.sh one directory too
    # high, skipped stages 2 and 3, and still exited 0.
    try:
        os.makedirs(config.get_reports_dir(), exist_ok=True)
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               ".last_run_reports"), "w") as _f:
            _f.write(config.get_reports_dir())
    except OSError:
        pass

    if args.albuminuria_upcr:
        config.ALBUMINURIA_INCLUDE_UPCR = True

    if args.no_cache:
        config.USE_COHORT_CACHE = False
    if args.refresh_cache:
        from src.data_preprocessing import clear_cohort_cache
        clear_cohort_cache()

    from src import parallel
    devices = parallel.resolve_devices(args.gpus)

    started = datetime.now()
    print(f"\n{'#' * 70}")
    print(f"# AKI-CKD PREDICTION PIPELINE")
    print(f"# started   : {started:%Y-%m-%d %H:%M:%S}")
    data_label = ("smoke (coherent synthetic)" if config.USE_SMOKE_DATA
                  else "nonsense (column-shuffled)" if config.USE_NONSENSE_DATA
                  else "secure server")
    print(f"# data      : {data_label}")
    print(f"# tuning    : {args.tuning}")
    if config.ALBUMINURIA_INCLUDE_UPCR:
        print(f"# albuminuria: SENSITIVITY ARM — uPCR fallback enabled")
    print(f"# devices   : {parallel.describe_devices(devices)}")
    if args.sequential:
        print(f"# threads   : OpenMP pinned to 1 (--sequential; see src/parallel.py)")
    print(f"# results   : {config.get_experiments_dir()}")
    print(f"# reports   : {config.get_reports_dir()}")

    _require_optuna(args.tuning)

    setup_global_style()
    os.makedirs(config.get_reports_dir(), exist_ok=True)
    write_environment_record(config.get_reports_dir())
    print(f"{'#' * 70}")

    if args.etl or args.etl_only:
        run_etl_stage()

    if args.etl_only:
        reports = config.get_reports_dir()
        print(f"\n{'#' * 70}")
        print("# --etl-only: stopping before training.")
        print("#")
        print("# Review these before running the models -- a wrong lab merge")
        print("# propagates into every expanded-feature result:")
        print(f"#   {os.path.join(reports, 'lab_normalization_audit.csv')}")
        print(f"#   {os.path.join(reports, 'feature_inventory.csv')}")
        print("#")
        print("# Then re-run with neither --etl-only nor --etl. The ETL is off")
        print("# by default, so the features.csv this just built is reused.")
        print("# (--skip-etl is run_all.sh's flag; run_pipeline.py rejects it.)")
        print(f"{'#' * 70}\n")
        return

    if args.population_only:
        run_population_only_stage(args)
        return

    if args.analyses_only:
        from src.analysis.predictions import find_experiment_dirs
        experiment_dirs = find_experiment_dirs(config.get_experiments_dir())
        if not experiment_dirs:
            raise SystemExit(
                f"--analyses-only found no *_fold_results directories in "
                f"{config.get_experiments_dir()}. Train first.")
        print(f"\nFound {len(experiment_dirs)} existing experiment(s): "
              f"{sorted(experiment_dirs)}")
    else:
        experiment_dirs = run_training_stage(args, devices)
        # --experiments narrows what gets TRAINED. It must not narrow what gets
        # REPORTED: ordering.json drives the evaluation script, the NRI calls
        # and every table downstream, so writing only the retrained subset
        # silently reduces the paper to whatever was last refitted. Merge in the
        # experiments already on disk, with this run's directories winning.
        from src.analysis.predictions import find_experiment_dirs
        on_disk = find_experiment_dirs(config.get_experiments_dir())
        on_disk.update(experiment_dirs)
        if len(on_disk) > len(experiment_dirs):
            print(f"\n[Ordering] carrying forward "
                  f"{len(on_disk) - len(experiment_dirs)} experiment(s) not "
                  f"retrained in this run")
        experiment_dirs = on_disk

    # Written once here, so the analyses, the evaluation script and the NRI
    # sweep all reference the same file for the directories this run produced.
    ordering_path = (write_ordering_file(experiment_dirs) if experiment_dirs
                     else None)

    if not args.skip_analyses:
        run_analyses_stage(args, experiment_dirs, ordering_path)

    if args.emit_eval_commands and experiment_dirs:
        emit_eval_commands(experiment_dirs, args, ordering_path)

    elapsed = datetime.now() - started
    print(f"\n{'#' * 70}")
    print(f"# Pipeline complete in {elapsed}")
    print(f"# Manuscript-ready tables: {config.get_reports_dir()}")
    print(f"# Next: bash {os.path.join(config.get_reports_dir(), 'run_evaluation.sh')}")
    print(f"{'#' * 70}\n")


if __name__ == "__main__":
    main()
