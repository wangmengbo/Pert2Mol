"""GDP held-parent functional scoring from fold-local measured RNA."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

def parent_smiles(smiles):
    """Conservative structure grouping: parent, neutralized, stereo ignored."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Missing SMILES")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = rdMolStandardize.FragmentParent(rdMolStandardize.Cleanup(mol))
    mol = rdMolStandardize.Uncharger().uncharge(mol)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


ARMS = ("paired", "difference", "treatment", "concat")
CONTEXT = ["cell_line", "dose", "timepoint"]
TAU, SEED, N_DRAWS = 0.6, 42, 10
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
RDLogger.DisableLog("rdApp.*")


def fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    return FP.GetFingerprint(mol)


fingerprint = lru_cache(maxsize=12000)(fingerprint)
parent_smiles = lru_cache(maxsize=128)(parent_smiles)


def unit(vector):
    centered = vector - vector.mean(axis=-1, keepdims=True)
    scale = np.linalg.norm(centered, axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return centered / scale


def derangements(count, rng):
    if count < 2:
        return np.empty((0, count), dtype=int)
    # Fisher–Yates permutations uniformly conditioned on excluding fixed points.
    original = np.arange(count)
    results = []
    while len(results) < 256:
        sample = rng.permutation(count)
        if np.all(sample != original):
            results.append(sample)
    return np.stack(results)


def attempts(runs_dir, fold, arm):
    path = runs_dir / f"fold{fold}_{arm}_seed42/evaluation/generated.csv"
    cols = ["target_smiles", "cell_line", "dose", "timepoint", "pair_id", "sample_id",
            "control_sample_id", "condition_id", "conditioning_mode", "draw", "seed",
            "noise_seed", "canonical_generated_smiles", "valid"]
    frame = pd.read_csv(path, usecols=cols, dtype={"sample_id": str, "control_sample_id": str})
    frame = frame[frame.conditioning_mode.eq("correct")].sort_values(["condition_id", "draw"])
    assert not frame.duplicated(["condition_id", "draw"]).any()
    assert frame.groupby("condition_id").draw.agg(set).map(lambda x: x == set(range(N_DRAWS))).all()
    assert frame.seed.eq(SEED).all()
    return frame.reset_index(drop=True)


def read_fold(manifest_dir, runs_dir, fold, pairs, compounds):
    fold_arrays = manifest_dir / "arrays" / f"fold_{fold}"
    cache = np.load(fold_arrays / "expression.npy", mmap_mode="r")
    indices = pd.Series(np.arange(len(cache)), index=np.load(fold_arrays / "row_positions.npy"))
    assert cache.shape[1] == 2000 and indices.index.is_unique
    split = compounds[compounds.fold.eq(fold)].copy()
    assert split.groupby("parent").split.nunique().eq(1).all(), (fold, "parent leakage")
    assert split.parent.nunique() == 39
    meta = pairs.merge(split[["chemical_id", "split"]], on="chemical_id", validate="m:1")

    def delta(frame):
        return (cache[indices.loc[frame.rna_row].to_numpy()]
                - cache[indices.loc[frame.control_rna_row].to_numpy()]).astype(np.float64)

    fit = meta[meta.split.eq("train")].drop_duplicates(["condition_id", "rna_row", "control_rna_row"]).copy()
    assert not fit.duplicated(["condition_id", "rna_row"]).any()
    assert fit.rna_control_match.eq("cell_line+time+plate").all()
    fit_delta = delta(fit)
    fit = fit.reset_index(drop=True)
    references = {}
    for key, group in fit.groupby(CONTEXT):
        per_parent = list(group.groupby("parent"))
        structures = [g.canonical_smiles.iloc[0] for _, g in per_parent]
        assert all(g.canonical_smiles.nunique() == 1 for _, g in per_parent)
        profiles = np.stack([fit_delta[g.index].mean(axis=0) for _, g in per_parent])
        references[key] = ([p for p, _ in per_parent], structures, profiles)

    all_arms = {arm: attempts(runs_dir, fold, arm) for arm in ARMS}
    roster_cols = [c for c in all_arms["paired"].columns if c not in ("canonical_generated_smiles", "valid")]
    for arm in ARMS[1:]:
        pd.testing.assert_frame_equal(all_arms["paired"][roster_cols], all_arms[arm][roster_cols])
    roster = all_arms["paired"].drop_duplicates("condition_id")[roster_cols].copy()
    roster = roster.merge(meta[["pair_id", "condition_id", "rna_row", "control_rna_row",
                                "rna_sample_id", "control_rna_sample_id", "canonical_smiles",
                                "parent", "split", "rna_control_match", *CONTEXT]],
                          on=["pair_id", "condition_id", *CONTEXT], validate="1:1")
    assert (roster.target_smiles == roster.canonical_smiles).all()
    assert (roster.sample_id == roster.rna_sample_id).all()
    assert (roster.control_sample_id == roster.control_rna_sample_id).all()
    assert roster.rna_control_match.eq("cell_line+time+plate").all()
    assert roster.split.eq("test").all() and len(roster) == roster.condition_id.nunique()
    assert set(roster.condition_id) == set(meta[meta.split.eq("test")].condition_id)
    roster = roster.reset_index(drop=True)
    truth = unit(delta(roster))
    assert np.isfinite(truth).all()
    return all_arms, roster, truth, references


def draw_scores(fold, arms, roster, truth, references):
    candidates = {arm: {name: g for name, g in frame.groupby("condition_id")}
                  for arm, frame in arms.items()}
    rows = []
    rng = np.random.default_rng(99037 + fold)
    for context, query_set in roster.groupby(CONTEXT):
        names, structures, profiles = references[context]
        assert not query_set.parent.duplicated().any()
        assert set(query_set.parent).isdisjoint(names)
        assert len(names) >= N_DRAWS
        ref_fp = [fingerprint(s) for s in structures]
        profiles_unit = unit(profiles)
        assert np.isfinite(profiles_unit).all()
        context_mean = unit(profiles.mean(axis=0))
        shuffled = derangements(len(query_set), rng)
        for pos, query in enumerate(query_set.itertuples()):
            measured = truth[query.Index]
            donor = truth[query_set.index.to_numpy()[shuffled[:, pos]]]
            donor_mean = donor.mean(axis=0) if len(donor) else np.full_like(measured, np.nan)
            base = float(context_mean @ measured)
            ranking = np.argsort(-(profiles_unit @ measured), kind="stable")[:N_DRAWS]
            random_cache = {}

            def random_score(n):
                if n not in random_cache:
                    picks = np.stack([rng.choice(len(names), n, replace=False) for _ in range(128)])
                    random_cache[n] = float((unit(profiles[picks].mean(axis=1)) @ measured).mean())
                return random_cache[n]

            def score(arm, draw, smiles, valid):
                row = dict(fold=fold, seed=SEED, arm=arm, condition_id=query.condition_id,
                           query_parent=query.parent, cell_line=context[0], dose=context[1], timepoint=context[2],
                           draw=draw, smiles=smiles, valid=int(valid), reference_parents=len(names),
                           permutation_donor_parents=max(0, len(query_set)-1),
                           context_pearson=base, neighbour_count=0, nearest_parent=None,
                           nearest_similarity=np.nan, neighbour_parents=None, neighbour_similarities=None,
                           pearson=np.nan, random_matched=np.nan, re_paired_pearson=np.nan)
                if valid:
                    sim = np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprint(smiles), ref_fp))
                    nearest = int(sim.argmax())
                    nn = np.flatnonzero(sim >= TAU)
                    row.update(nearest_parent=names[nearest], nearest_similarity=sim[nearest], neighbour_count=len(nn))
                    if len(nn):
                        predicted = unit(profiles[nn].mean(axis=0))
                        row.update(neighbour_parents=";".join(names[i] for i in nn),
                                   neighbour_similarities=";".join(f"{sim[i]:.9g}" for i in nn),
                                   pearson=float(predicted @ measured), re_paired_pearson=float(predicted @ donor_mean),
                                   random_matched=random_score(len(nn)))
                return row

            for arm in ARMS:
                generated = candidates[arm][query.condition_id]
                for row in generated.itertuples():
                    rows.append(score(arm, row.draw, row.canonical_generated_smiles, row.valid))
            for draw, index in enumerate(ranking):
                rows.append(score("phenotype_nearest10", draw, structures[index], True))
    return pd.DataFrame(rows)


def summarize(draws):
    draws = draws.assign(gain_context=draws.pearson - draws.context_pearson,
                         gain_random=draws.pearson - draws.random_matched,
                         gain_permutation=draws.pearson - draws.re_paired_pearson,
                         context_covered=draws.context_pearson.where(draws.pearson.notna()))
    keys = ["fold", "seed", "arm", "query_parent", "condition_id"]
    query = draws.groupby(keys).agg(
        total=("draw", "size"), valid=("valid", "sum"), scored=("pearson", "count"),
        distinct_scored=("smiles", lambda s: s[draws.loc[s.index, "pearson"].notna()].nunique()),
        **{m: (m, "mean") for m in ("pearson", "context_pearson", "context_covered",
            "random_matched", "re_paired_pearson", "gain_context", "gain_random", "gain_permutation")}).reset_index()
    coverage = []
    estimates = []

    def estimate(arm, metric, each):
        each = each[each[metric].notna()]
        parent = each.groupby(["fold", "query_parent"])[metric].mean()
        n = len(parent)
        value = parent.mean()
        lo = hi = np.nan
        if n >= 2:
            rng = np.random.default_rng(51135)
            scores = np.zeros(10000)
            variable = False
            for _, stratum in parent.groupby(level="fold"):
                values = stratum.to_numpy()
                variable |= len(values) > 1
                scores += rng.choice(values, size=(10000, len(values)), replace=True).sum(axis=1)
            if variable:
                lo, hi = np.percentile(scores / n, [2.5, 97.5])
        estimates.append(dict(arm=arm, metric=metric, estimate=value, ci95_low=lo, ci95_high=hi,
                              parents=n, queries=len(each), folds=parent.index.get_level_values("fold").nunique()))

    for arm, group in query.groupby("arm"):
        d = draws[draws.arm.eq(arm)]
        covered = group[group.scored.gt(0)]
        coverage.append(dict(arm=arm, total_attempts=len(d), valid_attempts=d.valid.sum(),
                             scored_attempts=d.pearson.count(), distinct_scored_structures=d[d.pearson.notna()].smiles.nunique(),
                             queries=len(group), covered_queries=len(covered),
                             parents=group.query_parent.nunique(), covered_parents=covered.query_parent.nunique()))
        for metric in query.columns[9:]:
            estimate(arm, metric, group)

    for compare in ARMS[1:]:
        same = query[query.arm.isin(["paired", compare])].pivot(
            index=["fold", "query_parent", "condition_id"], columns="arm", values="gain_context")
        estimate(f"paired_minus_{compare}", "gain_context",
                 (same.paired - same[compare]).rename("gain_context").reset_index())
    return draws, query, pd.DataFrame(coverage), pd.DataFrame(estimates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True,
                        help="Directory containing pairs.csv, compounds.csv and arrays/fold_N")
    parser.add_argument("--runs-dir", type=Path, required=True,
                        help="Seed-42 run directories foldN_ARM_seed42/evaluation/generated.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = args.output_dir
    result.mkdir(parents=True)
    pairs = pd.read_csv(args.manifest_dir / "pairs.csv",
                        dtype={"rna_sample_id": str, "control_rna_sample_id": str}).rename(columns={"time": "timepoint"})
    compounds = pd.read_csv(args.manifest_dir / "compounds.csv")
    pair_parent = compounds.drop_duplicates("chemical_id").set_index("chemical_id").canonical_smiles.map(parent_smiles)
    pairs["parent"] = pairs.chemical_id.map(pair_parent)
    compounds["parent"] = compounds.chemical_id.map(pair_parent)
    blocks = []
    for fold in range(5):
        blocks.append(draw_scores(fold, *read_fold(args.manifest_dir, args.runs_dir, fold, pairs, compounds)))
        print(f"Fold {fold} complete", flush=True)
    draws, query, coverage, estimates = summarize(pd.concat(blocks, ignore_index=True))
    assert query.groupby("arm").size().eq(206).all()
    assert coverage.total_attempts.eq(2060).all()
    for name, frame in (("attempts", draws), ("queries", query), ("coverage", coverage), ("estimates", estimates)):
        frame.to_csv(result / f"{name}.csv", index=False, compression=None)
    result_files = sorted(result.glob("*.csv"))
    receipt = {"status": "complete", "seed": SEED, "threshold": TAU, "folds": 5,
               "gdp_moa_target_status": "unscored_no_verified_annotation_map",
               "covered_queries": coverage.set_index("arm").covered_queries.to_dict(),
               "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result_files}}
    pending = result / "verified.tmp"
    pending.write_text(json.dumps(receipt, indent=2) + "\n")
    pending.replace(result / "verified.json")


if __name__ == "__main__":
    main()
