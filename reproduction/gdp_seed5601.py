"""Select and score the GDP seed-5601 condition-held-out development runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ARMS = ("treatment", "difference", "concat", "paired")
SETTINGS = {
    "guided": ((4, 5), (15000, 15000, 15000, 15000)),
    "unguided": ((1, 1), (5000, 15000, 15000, 15000)),
}
METRICS = ("target_tanimoto", "valid", "exact_parent_match", "novel")
SOURCE_KEYS = ["condition_id", "target_compound", "target_parent_smiles",
               "draw", "seed", "noise_seed", "conditioning_mode"]


def read_json(path):
    return json.loads(path.read_text())


def select(run, arm):
    """Use the inner-only all-attempt Tanimoto, choosing the earlier tied step."""
    candidates = []
    for name, step in (("frozen_flow", 5000), ("last", 15000)):
        directory = run / "inner" / arm / name
        summary = read_json(directory / "summary.json")
        receipt = read_json(directory / "evaluation_complete.json")
        assert receipt["expected_rows"] == receipt["raw_rows"] == 144
        assert receipt["outer_test_scored"] is False and receipt["actual_view"] == "selector"
        assert receipt["checkpoint_step"] == summary["metadata"]["checkpoint_step"] == step
        assert receipt["checkpoint_sha256"] == summary["metadata"]["checkpoint_sha256"]
        value = summary["structural_conditioning_specificity"]["correct"]["compound_macro"]["target_tanimoto"]["mean"]
        assert np.isfinite(value)
        candidates.append(dict(step=step, score=value, checkpoint_sha256=receipt["checkpoint_sha256"]))
    return dict(status="complete", arm=arm, seed=5601, candidates=candidates,
                chosen=max(candidates, key=lambda c: (c["score"], -c["step"])))


def interval(values):
    values = np.asarray(values, dtype=float)
    assert values.ndim == 1 and len(values) > 1 and np.isfinite(values).all()
    rng = np.random.default_rng(5021)
    draws = values[rng.integers(0, len(values), (10000, len(values)))].mean(axis=1)
    return float(values.mean()), *np.quantile(draws, [.025, .975]).tolist()


def score_frame(frame):
    assert len(frame) == 780 and frame.training_seed.eq(5601).all()
    assert set(frame.conditioning_mode) == {"correct", "shuffled"}
    assert frame.loc[frame.conditioning_mode.eq("shuffled"), "exact_context_match"].eq(True).all()
    assert frame.target_parent_smiles.nunique() == frame.condition_id.nunique() == 39
    assert frame.groupby("condition_id").target_parent_smiles.nunique().eq(1).all()
    assert not frame.duplicated(["condition_id", "draw", "conditioning_mode"]).any()
    assert frame.groupby(["condition_id", "conditioning_mode"]).draw.agg(set).map(lambda draws: draws == set(range(10))).all()
    assert frame.seed.eq(42).all() and frame.valid.isin([0, 1]).all()
    assert frame.target_tanimoto.where(frame.valid.eq(0), 0).eq(0).all()
    return {
        mode: group.groupby("target_parent_smiles")[list(METRICS)].mean()
        for mode, group in frame.groupby("conditioning_mode")
    }


def report(run, setting):
    guidance, steps = SETTINGS[setting]
    scores = {}
    rows = []
    source_keys = None

    def add(arm, metric, result, contrast="absolute", step=None):
        mean, lower, upper = result
        rows.append(dict(arm=arm, training_seed=5601, selected_flow_step=step,
                         status="complete", parents=39, correct_draws=390, metric=metric,
                         mean=mean, lower=lower, upper=upper, contrast=contrast))

    for arm, step in zip(ARMS, steps, strict=True):
        directory = run / "development" / arm
        choice = read_json(run / "selection" / f"{arm}.json")
        summary = read_json(directory / "summary.json")
        receipt = read_json(directory / "evaluation_complete.json")
        metadata = summary["metadata"]
        assert choice["arm"] == arm and choice["status"] == "complete" and choice["seed"] == 5601
        assert receipt["expected_rows"] == receipt["raw_rows"] == 780
        assert receipt["outer_test_scored"] is False and receipt["actual_view"] == "development"
        assert receipt["checkpoint_step"] == choice["chosen"]["step"] == metadata["checkpoint_step"] == step
        assert receipt["checkpoint_sha256"] == choice["chosen"]["checkpoint_sha256"] == metadata["checkpoint_sha256"]
        assert (metadata["cfg_image"], metadata["cfg_rna"]) == guidance
        assert metadata["steps"] == 50 and metadata["draws"] == 10
        frame = pd.read_csv(directory / "generated.csv", keep_default_na=False)
        scores[arm] = score_frame(frame)
        keys = frame[SOURCE_KEYS].sort_values(["conditioning_mode", "condition_id", "draw"]).reset_index(drop=True)
        if source_keys is None:
            source_keys = keys
        pd.testing.assert_frame_equal(keys, source_keys)
        for metric in METRICS:
            add(arm, metric, interval(scores[arm]["correct"][metric]), step=step)
        valid_novelty = summary["chemical_quality"]["correct"]["novelty_among_valid"]
        if valid_novelty is not None:
            add(arm, "novelty_among_valid", (valid_novelty, None, None), step=step)
        for k in ("top1", "top10"):
            add(arm, f"fingerprint_{k}", (metadata["head_fingerprint_retrieval"][k], None, None), step=step)

    for arm in ("difference", "treatment", "concat"):
        effect = scores["paired"]["correct"].target_tanimoto - scores[arm]["correct"].target_tanimoto
        add("paired", "target_tanimoto", interval(effect), contrast=f"paired_minus_{arm}")
    for arm in ARMS:
        effect = scores[arm]["correct"].target_tanimoto - scores[arm]["shuffled"].target_tanimoto
        add(arm, "target_tanimoto", interval(effect), contrast=f"{arm}_correct_minus_permuted")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    selector = subs.add_parser("select")
    selector.add_argument("--run-dir", type=Path, required=True)
    selector.add_argument("--arm", choices=ARMS, required=True)
    selector.add_argument("--output", type=Path, required=True)
    scorer = subs.add_parser("report")
    scorer.add_argument("--run-dir", type=Path, required=True,
                        help="Saved seed-5601 development and selection exports")
    scorer.add_argument("--setting", choices=SETTINGS, required=True)
    scorer.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "select":
        result = select(args.run_dir, args.arm)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        report(args.run_dir, args.setting).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
