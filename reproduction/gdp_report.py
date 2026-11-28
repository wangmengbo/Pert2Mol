"""Strict CPU-only report for all five folds and four revision representations.

No run is optional. Raw draws are checked against the manifest before pooling;
each compound contributes held-out predictions from exactly one fold per model.
The statistics use gdp_generate's compound-macro and bootstrap definitions.
Figures describe the observed estimates and do not assume any model wins.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from gdp_generate import (CHEMICAL_METRICS, SPECIFICITY_METRICS, MATCH_LEVELS,
                               bootstrap_compounds, compound_means, matching_tier, summarize)
from gdp_train import save_json


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("paired", "treatment", "difference", "concat")
FOLDS = tuple(range(5))
LABELS = {"paired": "Paired cross-attention", "treatment": "Treatment only",
          "difference": "Difference", "concat": "Concatenation + MLP"}
DISPLAY = {"valid": "Raw-draw validity", "novel": "Novel fraction (all draws)", "qed": "QED (invalid = 0)",
           "target_tanimoto": "Target Morgan Tanimoto", "exact_match": "Exact structure recovery",
           "retrieval_top1": "Latent retrieval Hit@1", "retrieval_top5": "Latent retrieval Hit@5",
           "retrieval_top10": "Latent retrieval Hit@10", "retrieval_top20": "Latent retrieval Hit@20"}
REQUIRED_FILES = ("config.json", "parameters.json", "training_complete.json",
                  "evaluation/summary.json", "evaluation/generated.csv")
INFERENCE_BATCH_SETTINGS = ("task_batch_size", "draws_per_batch", "decode_batch_size",
                            "bf16_decode", "decoder_precision")


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def as_bool(value):
    if value in (True, 1, "True", "true", "1"):
        return True
    if value in (False, 0, "False", "false", "0"):
        return False
    raise ValueError(f"Not a boolean: {value!r}")


def raw_rows(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"Empty generated CSV: {path}")
    required = set(CHEMICAL_METRICS + SPECIFICITY_METRICS) | {
        "target_compound", "target_smiles", "condition_id", "conditioning_mode",
        "conditioning_compound", "conditioning_condition_id", "seed", "draw", "noise_seed",
        "canonical_generated_smiles", "exact_context_match", "shuffle_match_level",
        "cell_line", "dose", "timepoint"}
    missing = required - rows[0].keys()
    if missing:
        raise ValueError(f"Missing raw fields in {path}: {sorted(missing)}")
    for row in rows:
        for key in ("seed", "draw", "noise_seed"):
            row[key] = int(row[key])
        for key in CHEMICAL_METRICS + SPECIFICITY_METRICS:
            row[key] = float(row[key])
            if not np.isfinite(row[key]) or not 0 <= row[key] <= 1:
                raise ValueError(f"Invalid {key} in {path}: {row[key]}")
        row["exact_context_match"] = as_bool(row["exact_context_match"])
        if row["valid"] not in (0, 1):
            raise ValueError(f"Nonbinary validity in {path}")
        if not row["valid"] and any(row[key] != 0 for key in ("novel", "qed", "target_tanimoto", "exact_match")):
            raise ValueError(f"Invalid draws must contribute zero to generation metrics: {path}")
        if bool(row["canonical_generated_smiles"]) != bool(row["valid"]):
            raise ValueError(f"Canonical structure / validity disagreement: {path}")
    return rows


def manifest_expectations(directory):
    compounds = read_csv(directory / "compounds.csv")
    pairs = read_csv(directory / "pairs.csv")
    tests = {fold: {row["compound"] for row in compounds
                    if int(row["fold"]) == fold and row["split"] == "test"} for fold in FOLDS}
    owner = {}
    for fold, names in tests.items():
        if not names:
            raise ValueError(f"Manifest has no test compounds in fold {fold}")
        for compound in names:
            if compound in owner:
                raise ValueError(f"Compound held out more than once: {compound}")
            owner[compound] = fold
    all_compounds = {row["compound"] for row in compounds}
    if set(owner) != all_compounds:
        raise ValueError("Five test folds do not cover exactly all manifest compounds")
    conditions = {fold: {row["condition_id"]: row["compound"] for row in pairs if row["compound"] in tests[fold]}
                  for fold in FOLDS}
    smiles = {row["canonical_smiles"] for row in compounds}
    return tests, conditions, smiles


def row_key(row):
    return row["condition_id"], row["seed"], row["draw"], row["conditioning_mode"]


def matched_input_signature(rows):
    fields = ("target_compound", "target_smiles", "conditioning_compound", "conditioning_condition_id",
              "noise_seed", "exact_context_match", "shuffle_match_level", "pair_id")
    return {row_key(row): tuple(row.get(field) for field in fields) for row in rows}


def validate_run(rows, metadata, conditions, expected_compounds, candidate_smiles, label):
    if metadata.get("split") != "test" or metadata.get("smoke_subset") is not False:
        raise ValueError(f"{label}: requires a full held-out test evaluation, not a smoke/validation subset")
    if metadata.get("conditions") != len(conditions) or metadata.get("full_split_conditions") != len(conditions):
        raise ValueError(f"{label}: evaluation condition count differs from manifest")
    if set(metadata.get("candidate_smiles", [])) != candidate_smiles:
        raise ValueError(f"{label}: retrieval candidate library differs from the full unique manifest library")
    if {row["target_compound"] for row in rows} != expected_compounds:
        raise ValueError(f"{label}: missing or extra held-out compounds")
    expected = {(condition, seed, draw, mode)
                for condition in conditions for seed in metadata["seeds"]
                for draw in range(metadata["draws_per_condition_per_seed"])
                for mode in ("correct", "shuffled")}
    keys = [row_key(row) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError(f"{label}: raw draws are missing, duplicated, or unexpectedly added")
    targets = {}
    for row in rows:
        if conditions[row["condition_id"]] != row["target_compound"]:
            raise ValueError(f"{label}: target compound does not match original condition")
        targets.setdefault(row["condition_id"], row)
    exact_by_target = {}
    for row in rows:
        donor = targets.get(row["conditioning_condition_id"])
        if donor is None or donor["target_compound"] != row["conditioning_compound"]:
            raise ValueError(f"{label}: conditioning profile identity is inconsistent")
        if row["conditioning_mode"] == "shuffled":
            if row["target_compound"] == row["conditioning_compound"]:
                raise ValueError(f"{label}: shuffled donor uses the original compound")
            tier = matching_tier(row, donor)
            if row["shuffle_match_level"] != MATCH_LEVELS[tier] or row["exact_context_match"] != (tier == 0):
                raise ValueError(f"{label}: exact-context flag disagrees with donor metadata")
            exact_by_target[row["condition_id"]] = tier == 0
        elif row["conditioning_condition_id"] != row["condition_id"]:
            raise ValueError(f"{label}: correct mode does not use its original target profile")
    for row in rows:
        if row["exact_context_match"] != exact_by_target[row["condition_id"]]:
            raise ValueError(f"{label}: correct and shuffled exact-context flags differ")
    # Both modes must also share the exact initial noise, not merely a seed label.
    noise = defaultdict(set)
    for row in rows:
        noise[(row["condition_id"], row["seed"], row["draw"])].add(row["noise_seed"])
    if any(len(values) != 1 for values in noise.values()):
        raise ValueError(f"{label}: paired modes have different initial-noise seeds")


def load_all_runs(args):
    paths = {(fold, variant): args.runs_dir / f"fold{fold}_{variant}_seed{args.training_seed}"
             for fold in FOLDS for variant in VARIANTS}
    missing = [str(directory / filename) for directory in paths.values() for filename in REQUIRED_FILES
               if not (directory / filename).is_file()]
    if missing:
        raise FileNotFoundError("Incomplete five-fold comparison; no runs were skipped. Missing files:\n" + "\n".join(missing))
    tests, conditions, candidates = manifest_expectations(args.manifest_dir)
    rows_by_variant = {variant: [] for variant in VARIANTS}
    budgets, provenance = [], []
    reference_settings, reference_training = None, None
    reference_sources, reference_evaluator = None, None
    per_fold_signatures = {}
    for (fold, variant), directory in paths.items():
        config = read_json(directory / "config.json")
        complete = read_json(directory / "training_complete.json")
        if (config.get("seed"), config.get("fold"), config.get("representation")) != (args.training_seed, fold, variant):
            raise ValueError(f"Run identity disagrees with directory: {directory}")
        if complete.get("steps") != config.get("flow_steps"):
            raise ValueError(f"Training is incomplete: {directory}")
        training_settings = {key: config.get(key) for key in (
            "n_genes", "batch_size", "pretrain_steps", "flow_steps", "lr", "encoder_lr_multiplier", "sra_weight")}
        sources = config.get("source_sha256", {})
        required_sources = {"gdp_train.py", "gdp_data.py", "gdp_encoders.py", "models_sra.py"}
        if not required_sources.issubset(sources) or any(len(value) != 64 for value in sources.values()):
            raise ValueError(f"Training source hashes missing or invalid: {directory}")
        if reference_sources is None:
            reference_sources = sources
        elif sources != reference_sources:
            raise ValueError(f"Training source hashes differ across runs: {directory}")
        if reference_training is None:
            reference_training = training_settings
        elif training_settings != reference_training:
            raise ValueError(f"Training budget/settings differ across matched runs: {directory}")
        stored = read_json(directory / "evaluation/summary.json")["metadata"]
        evaluator = stored.get("evaluator_sha256", "")
        if len(evaluator) != 64:
            raise ValueError(f"Evaluator source hash missing or invalid: {directory}")
        if reference_evaluator is None:
            reference_evaluator = evaluator
        elif evaluator != reference_evaluator:
            raise ValueError(f"Evaluator source hashes differ across runs: {directory}")
        if (stored.get("fold"), stored.get("representation")) != (fold, variant):
            raise ValueError(f"Evaluation identity disagrees with directory: {directory}")
        settings = {key: stored.get(key) for key in ("draws_per_condition_per_seed", "steps", "seeds", "cfg_image", "cfg_rna", "decoder")}
        present_batch_settings = set(INFERENCE_BATCH_SETTINGS).intersection(stored)
        if present_batch_settings:
            missing_batch_settings = set(INFERENCE_BATCH_SETTINGS) - stored.keys()
            if missing_batch_settings:
                raise ValueError(f"Incomplete inference batching/precision settings in {directory}: "
                                 f"missing {sorted(missing_batch_settings)}")
            settings.update({key: stored[key] for key in INFERENCE_BATCH_SETTINGS})
        # Historical fixtures are accepted only if every run omits the complete
        # extension. A legacy/new mixture differs in dictionary keys and fails.
        if reference_settings is None:
            reference_settings = settings
        elif settings != reference_settings:
            raise ValueError(f"Inference settings differ across matched runs: {directory}")
        rows = raw_rows(directory / "evaluation/generated.csv")
        validate_run(rows, stored, conditions[fold], tests[fold], candidates, str(directory))
        signature = matched_input_signature(rows)
        if fold not in per_fold_signatures:
            per_fold_signatures[fold] = signature
        elif signature != per_fold_signatures[fold]:
            raise ValueError(f"Conditions, noise, or shuffled donors differ across variants: {directory}")
        rows_by_variant[variant].extend(rows)
        counts = read_json(directory / "parameters.json")
        budgets.append({"fold": fold, "representation": variant, "training_seed": args.training_seed,
                        "encoder_parameters": int(counts["encoder"]), "generator_parameters": int(counts["generator"]),
                        "total_parameters": int(counts["encoder"] + counts["generator"]),
                        "pretrain_steps": config["pretrain_steps"], "flow_steps": complete["steps"],
                        "best_validation_loss": complete.get("best_validation")})
        provenance.append({"fold": fold, "representation": variant, "run_dir": str(directory),
                           "test_compounds": len(tests[fold]), "test_conditions": len(conditions[fold]),
                           "raw_draws": len(rows), "training_source_sha256": sources, "evaluation_metadata": stored})
    if len({row["generator_parameters"] for row in budgets}) != 1:
        raise ValueError("Downstream generator parameter budgets differ")
    for variant in VARIANTS:
        if len({row["encoder_parameters"] for row in budgets if row["representation"] == variant}) != 1:
            raise ValueError(f"Encoder parameter budget varies between folds for {variant}")
    return rows_by_variant, budgets, provenance, reference_settings, reference_training


def estimate_columns(estimate):
    return {"mean": estimate["mean"], "ci95_low": estimate["ci95"][0], "ci95_high": estimate["ci95"][1],
            "compounds": estimate["compounds"]}


def contrast_compound_values(rows, metric):
    keyed = {row_key(row): row for row in rows}
    contrasts = []
    for row in rows:
        if row["conditioning_mode"] == "correct" and row["exact_context_match"]:
            counterpart = keyed[(row["condition_id"], row["seed"], row["draw"], "shuffled")]
            contrasts.append({"target_compound": row["target_compound"], "condition_id": row["condition_id"],
                              metric: row[metric] - counterpart[metric]})
    return compound_means(contrasts, metric)


def paired_variant_comparisons(rows_by_variant, repeats, seed):
    tables = []
    for alternative in VARIANTS[1:]:
        for scope, metrics in (("correct_conditioning", CHEMICAL_METRICS + SPECIFICITY_METRICS),
                               ("primary_exact_context_specificity", SPECIFICITY_METRICS)):
            for metric in metrics:
                values = {}
                for variant in ("paired", alternative):
                    rows = rows_by_variant[variant]
                    values[variant] = (compound_means([row for row in rows if row["conditioning_mode"] == "correct"], metric)
                                       if scope == "correct_conditioning" else contrast_compound_values(rows, metric))
                if set(values["paired"]) != set(values[alternative]):
                    raise ValueError(f"Unpaired compound support: {alternative}/{scope}/{metric}")
                differences = {compound: values["paired"][compound] - values[alternative][compound]
                               for compound in values["paired"]}
                estimate = bootstrap_compounds(differences, repeats, seed)
                tables.append({"comparison": f"paired_minus_{alternative}", "alternative": alternative,
                               "scope": scope, "metric": metric, **estimate_columns(estimate),
                               "contrast": "paired minus alternative" if scope == "correct_conditioning"
                               else "(correct-shuffled)_paired minus (correct-shuffled)_alternative"})
    return tables


def write_table(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty report table: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(directory, aggregates, comparisons, training_seed, compound_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = ("#225C88", "#B57528", "#33836F", "#86578F")
    footer = (f"5 compound-held-out folds; {compound_count} compounds; one training seed ({training_seed}). "
              "Bars: 95% compound-bootstrap CI.\nInvalid draws contribute zero to QED and target structural agreement; no best-of-N selection.")

    def dotplot(axis, estimates, labels, color_values, horizontal=False):
        for index, (estimate, color) in enumerate(zip(estimates, color_values)):
            if estimate["mean"] is None:
                if horizontal:
                    axis.text(0, index, "No exact-context matches", va="center", fontsize=8)
                else:
                    axis.text(index, 0, "N/A", ha="center", fontsize=8)
                continue
            mean, (low, high) = estimate["mean"], estimate["ci95"]
            error = np.array([[max(0, mean - low)], [max(0, high - mean)]])
            if horizontal:
                axis.errorbar(mean, index, xerr=error, fmt="o", capsize=4, color=color)
            else:
                axis.errorbar(index, mean, yerr=error, fmt="o", capsize=4, color=color)
        if horizontal:
            axis.set_yticks(range(len(labels)), labels)
            axis.invert_yaxis()
            axis.axvline(0, color="0.5", linewidth=0.8, linestyle="--")
        else:
            axis.set_xticks(range(len(labels)), labels, rotation=18, ha="right")
            axis.grid(axis="y", alpha=0.2)

    def export(figure, name):
        figure.text(0.02, 0.01, footer, fontsize=8, va="bottom")
        figure.tight_layout(rect=(0, 0.09, 1, 0.94))
        figure.savefig(directory / f"{name}.pdf", bbox_inches="tight")
        figure.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    figure.suptitle("Held-out compound evaluation: correct conditioning")
    for axis, metric in zip(axes.flat, ("target_tanimoto", "retrieval_top1", "valid", "qed")):
        family = "chemical_quality" if metric in CHEMICAL_METRICS else "structural_conditioning_specificity"
        estimates = [aggregates[variant][family]["correct"]["compound_macro"][metric] for variant in VARIANTS]
        dotplot(axis, estimates, [LABELS[v] for v in VARIANTS], colors)
        axis.set_ylabel(DISPLAY[metric])
        axis.set_ylim(-0.03, 1.03)
    export(figure, "heldout_quality_and_structure")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    figure.suptitle("Primary specificity: identical cell line, dose and timepoint")
    for axis, metric in zip(axes, ("target_tanimoto", "retrieval_top1")):
        estimates = [aggregates[v]["structural_conditioning_specificity"]["primary_exact_context_matched"]
                     ["paired_correct_minus_shuffled"][metric] for v in VARIANTS]
        labels = [f"{LABELS[v]} (n={estimate['compounds']})" for v, estimate in zip(VARIANTS, estimates)]
        dotplot(axis, estimates, labels, colors, horizontal=True)
        axis.set_xlabel(f"Correct − shuffled: {DISPLAY[metric]}")
    export(figure, "primary_context_matched_specificity")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    figure.suptitle("Paired representation versus alternatives: within-compound differences")
    for axis, scope in zip(axes, ("correct_conditioning", "primary_exact_context_specificity")):
        selected = [next(row for row in comparisons if row["alternative"] == variant
                         and row["scope"] == scope and row["metric"] == "target_tanimoto") for variant in VARIANTS[1:]]
        estimates = [{"mean": row["mean"], "ci95": [row["ci95_low"], row["ci95_high"]]} for row in selected]
        dotplot(axis, estimates, [LABELS[v] for v in VARIANTS[1:]], colors[1:], horizontal=True)
        axis.set_xlabel("Paired − alternative: target Tanimoto" if scope == "correct_conditioning"
                        else "Paired − alternative: specificity contrast")
    export(figure, "paired_representation_contrasts")


def build_report(args):
    rows_by_variant, budgets, provenance, inference, training = load_all_runs(args)
    aggregates = {variant: summarize(rows, args.bootstrap_repeats, args.bootstrap_seed)
                  for variant, rows in rows_by_variant.items()}
    metrics, raw, primary, secondary = [], [], [], []
    for variant, report in aggregates.items():
        for mode in ("correct", "shuffled"):
            chemical = report["chemical_quality"][mode]
            raw.append({"representation": variant, "conditioning_mode": mode,
                        **{key: chemical[key] for key in ("draws", "valid_draws", "raw_validity", "valid_unique_fraction", "novelty_among_valid", "qed_among_valid")}})
            for family, keys in (("chemical_quality", CHEMICAL_METRICS), ("structural_conditioning_specificity", SPECIFICITY_METRICS)):
                for metric in keys:
                    metrics.append({"representation": variant, "conditioning_mode": mode, "family": family,
                                    "metric": metric, **estimate_columns(report[family][mode]["compound_macro"][metric]),
                                    "training_seed": args.training_seed, "folds": 5})
        specificity = report["structural_conditioning_specificity"]
        exact = specificity["primary_exact_context_matched"]
        for metric in SPECIFICITY_METRICS:
            row = {"representation": variant, "metric": metric, "conditions": exact["conditions"],
                   "draw_pairs": exact["draw_pairs"], "status": exact["status"]}
            for mode in ("correct", "shuffled", "paired_correct_minus_shuffled"):
                row.update({f"{mode}_{key}": value for key, value in estimate_columns(exact[mode][metric]).items()})
            primary.append(row)
            secondary.append({"representation": variant, "metric": metric,
                              **estimate_columns(specificity["secondary_all_contexts"]["paired_correct_minus_shuffled"][metric]),
                              "interpretation": "Contains mismatched-context fallbacks; secondary and not a pure compound-specificity contrast"})
    comparisons = paired_variant_comparisons(rows_by_variant, args.bootstrap_repeats, args.bootstrap_seed)
    compound_count = len({row["target_compound"] for row in rows_by_variant["paired"]})
    report = {
        "design": {"training_seed": args.training_seed, "number_of_training_seeds": 1, "folds": list(FOLDS),
                   "variants": list(VARIANTS), "runs": 20, "heldout_compounds": compound_count,
                   "compound_seen_in_test_folds_per_variant": 1, "training_settings": training,
                   "inference_settings": inference, "bootstrap_repeats": args.bootstrap_repeats,
                   "bootstrap_seed": args.bootstrap_seed,
                   "training_source_sha256": provenance[0]["training_source_sha256"],
                   "run_evaluator_sha256": provenance[0]["evaluation_metadata"]["evaluator_sha256"],
                   "aggregation_statistics_source_sha256": hashlib.sha256((ROOT / "reproduction/gdp_generate.py").read_bytes()).hexdigest(),
                   "aggregation_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "interpretation": {
            "uncertainty": "Compound-bootstrap intervals quantify held-out compound variability for one training seed, not across-training-seed uncertainty.",
            "invalid_draws": "All raw draws retained. Invalid generations have validity=0, novelty contribution=0, QED=0, target Tanimoto=0 and exact recovery=0. Valid-only raw summaries are separately labelled.",
            "primary_specificity": "Only cross-compound shuffles with identical cell line, dose and timepoint; both modes filtered using the same target's donor match status.",
            "retrieval": "Identification among the deduplicated full manifest library, including held-out candidates; not de novo generation.",
            "parameter_budget": "Encoder and downstream flow parameter counts; frozen OpenPhenom and SMILES autoencoder excluded equally from all variants.",
            "novelty": "Novelty remains relative to each held-out fold's training compounds; no global training-library recomputation.",
            "biological_response": "Not measured by these chemical/structural tables. A separate measured-response evaluator is required.",
        },
        "aggregates": aggregates, "paired_variant_comparisons": comparisons,
        "parameter_budgets": budgets, "provenance": provenance,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in (("metrics_compound_macro.csv", metrics), ("chemical_raw_summary.csv", raw),
                            ("specificity_primary_exact_context.csv", primary),
                            ("specificity_secondary_all_contexts.csv", secondary),
                            ("paired_vs_variants.csv", comparisons), ("parameter_budget.csv", budgets)):
        write_table(args.output_dir / filename, table)
    save_json(args.output_dir / "report.json", report)
    make_figures(args.output_dir, aggregates, comparisons, args.training_seed, compound_count)
    text = [f"Pert2Mol revision comparison: 5 folds, 20 complete runs, {compound_count} held-out compounds, one training seed ({args.training_seed}).",
            "All values below are actual raw-draw results, equally weighted by target compound. Intervals resample compounds; they do not estimate training-seed variability.",
            "Invalid draws remain in the denominator. QED and target similarity are zero for invalid draws. No best-of-N selection.",
            "Primary specificity uses exactly matched cell line, dose and timepoint. Context fallbacks are reported separately.",
            "These tables measure chemistry and structural agreement, not induced biological responses.", ""]
    for variant in VARIANTS:
        correct = aggregates[variant]["structural_conditioning_specificity"]["correct"]["compound_macro"]["target_tanimoto"]
        specificity = aggregates[variant]["structural_conditioning_specificity"]["primary_exact_context_matched"]
        delta = specificity["paired_correct_minus_shuffled"]["target_tanimoto"]
        text.append(f"{variant}: correct target Tanimoto {correct['mean']:.4f}, 95% CI {correct['ci95']}; "
                    f"primary correct-minus-shuffled {delta['mean']}, 95% CI {delta['ci95']}, "
                    f"{specificity['compounds']} compounds / {specificity['conditions']} exact-matched conditions.")
    text.extend(["", "Use the CSV tables as the numerical report; plots summarize the same estimates.",
                 "Paired-minus-alternative contrasts are evaluated on the same compounds. A positive estimate is not assumed in advance."])
    (args.output_dir / "report.txt").write_text("\n".join(text) + "\n")
    print(f"Summarized all 20 complete runs into {args.output_dir}", flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=ROOT / "outputs/gdp/runs")
    p.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/gdp/manifests")
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/gdp/summary")
    p.add_argument("--training-seed", type=int, default=42)
    p.add_argument("--bootstrap-seed", type=int, default=42)
    p.add_argument("--bootstrap-repeats", type=int, default=2000)
    return p


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.bootstrap_repeats < 1:
        raise SystemExit("--bootstrap-repeats must be positive")
    try:
        build_report(arguments)
    except (ValueError, FileNotFoundError, KeyError) as error:
        raise SystemExit(f"Revision summary failed: {error}") from error
