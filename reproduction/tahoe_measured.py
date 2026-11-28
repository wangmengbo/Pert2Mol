"""Score independent, exact-structure measured Tahoe RNA responses."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd


GMT_SHA = "f22066af72e215ccb7b89d88e492c07e1eef17534c2ca7b0f9902cfecbbdd8e9"
METRICS = ("pearson", "up_jaccard", "down_jaccard", "hallmark_pearson")
SCOPES = ("cross_plate", "same_plate")
STRUCTURES = ("same_structure", "different_structure")



def programs(genes, gmt):
    assert len(genes) == len(set(genes)) == 2000
    assert hashlib.sha256(gmt.read_bytes()).hexdigest() == GMT_SHA
    positions = {gene: i for i, gene in enumerate(genes)}
    records, masks = [], []
    for line in gmt.read_text().splitlines():
        name, _, *members = line.split("\t")
        original = set(members)
        common = sorted(original & positions.keys())
        records.append(dict(program=name, members=len(original), observed=len(common), eligible=len(common) >= 5,
                            observed_genes=common))
        if len(common) >= 5:
            mask = np.zeros(len(genes))
            mask[[positions[gene] for gene in common]] = 1 / len(common)
            masks.append(mask)
    assert len(records) == len({r["program"] for r in records}) == 50 and len(masks) >= 20
    return records, np.stack(masks, axis=1)


def directional(vector):
    up = np.argsort(-vector, kind="stable")
    down = np.argsort(vector, kind="stable")
    return frozenset(up[vector[up] > 0][:50]), frozenset(down[vector[down] < 0][:50])


def jaccard(a, b):
    union = len(a | b)
    return len(a & b) / union if union else np.nan


def estimate(frame, metric):
    reduced = frame.dropna(subset=[metric])
    if reduced.empty:
        return None
    x = reduced.groupby(["seed", "parent", "condition_id"])[metric].mean().groupby(["seed", "parent"]).mean()
    combined = x.groupby("parent").mean().to_numpy()
    rng = np.random.default_rng(20261122)
    ci = None
    if len(combined) > 1:
        resampled = combined[rng.integers(len(combined), size=(10000, len(combined)))].mean(1)
        ci = np.percentile(resampled, [2.5, 97.5]).tolist()
    return dict(mean=float(combined.mean()), ci95=ci, n_compounds=len(combined),
                per_seed={str(k): float(v) for k, v in x.groupby("seed").mean().items()},
                origin="10,000 conditioning-canonical-compound resamples over fixed observed seed fits")


def mean_available(values):
    values = np.asarray(values).reshape(-1, len(METRICS))
    count = np.isfinite(values).sum(axis=0)
    return np.divide(np.nansum(values, axis=0), count,
                     out=np.full(len(METRICS), np.nan), where=count > 0)


def unit(values):
    centered = values - values.mean()
    norm = np.linalg.norm(centered)
    return centered / norm if norm else np.full(len(centered), np.nan)


def matches(dev, bank, dev_data, bank_data, masks):
    exact = bank.groupby(["canonical_smiles", "cell_line", "dose"], sort=False).indices
    nulls = dev.groupby(["plate", "cell_line", "dose"], sort=False).indices
    positions = {name: index for index, name in enumerate(dev.index)}

    @lru_cache(maxsize=None)
    def features(role, position):
        value = (dev_data if role == "dev" else bank_data)[position]
        return unit(value), *directional(value), unit(value @ masks)

    @lru_cache(maxsize=None)
    def compare(query, reference):
        a, u, d, h = features("dev", query)
        b, v, e, i = features("bank", reference)
        return float(a @ b), jaccard(u, v), jaccard(d, e), float(h @ i)

    @lru_cache(maxsize=None)
    def score(condition, generated):
        query = dev.loc[condition]
        if not generated:
            return []
        key = (generated, query.cell_line, query.dose)
        positions_of_bank = exact.get(key, ())
        results = []
        group = "same_structure" if generated == query.canonical_smiles else "different_structure"
        for scope in SCOPES:
            indices = []
            for i in positions_of_bank:
                current = bank.iloc[i]
                same = current.plate == query.plate
                if same != (scope == "same_plate"):
                    continue
                assert current.treatment_samples.isdisjoint(query.treatment_samples)
                if same:
                    assert current.correct_control_samples == query.correct_control_samples
                else:
                    assert current.correct_control_samples.isdisjoint(query.correct_control_samples)
                indices.append(i)
            if not indices:
                continue
            measured = bank.iloc[indices]
            samples = frozenset().union(*measured.treatment_samples)
            permutation = defaultdict(list)
            for i in nulls[query.plate, query.cell_line, query.dose]:
                donor = dev.iloc[i]
                if donor.canonical_smiles != query.canonical_smiles:
                    assert donor.treatment_samples.isdisjoint(samples | query.treatment_samples)
                    permutation[donor.canonical_smiles].append(i)
            real = mean_available([compare(positions[condition], i) for i in indices])
            reference = mean_available([mean_available([mean_available([compare(i, j) for j in indices])
                                                        for i in grouped]) for grouped in permutation.values()])
            result = dict(condition_id=condition, parent=query.canonical_smiles, generated=generated, scope=scope,
                          group=group, bank_conditions=json.dumps(measured.index.tolist()), bank_samples=len(samples),
                          null_parent_count=len(permutation),
                          null_conditions=json.dumps([[dev.index[i] for i in group] for group in permutation.values()]))
            for name, real_value, ref_value in zip(METRICS, real, reference, strict=True):
                result.update({name: real_value, f"null_{name}": ref_value, f"gain_{name}": real_value - ref_value})
            results.append(result)
        return results

    return score


def summarize(generated, measured, arms, seeds):
    output, by_seed, parents = [], [], []
    modes = ("correct", "whole_target_permutation")
    for arm, mode, scope, group, metric in product(arms, modes, SCOPES, STRUCTURES, METRICS):
        values = measured.loc[measured.arm.eq(arm) & measured.scope.eq(scope) & measured.group.eq(group)
                              & measured.control_type.eq(mode)]
        real = values.dropna(subset=[metric])
        gain = f"gain_{metric}"
        valid = values.dropna(subset=[gain])
        every = generated.loc[generated.arm.eq(arm) & generated.control_type.eq(mode)]
        keys = dict(arm=arm, mode=mode, scope=scope, group=group, metric=metric)
        output.append(dict(**keys, attempts=len(every), valid=int(every.valid.sum()), exact_measured_draws=len(values),
                           uncovered=len(every) - len(values), scored_draws=len(real), matched_null_draws=len(valid),
                           observation=estimate(real, metric), gain=estimate(valid, gain)))
        for seed in seeds:
            attempts = every.loc[every.seed.eq(seed)]
            scores = valid.loc[valid.seed.eq(seed)]
            by_seed.append(dict(**keys, seed=seed, attempts=len(attempts), valid=int(attempts.valid.sum()),
                                exact_measured_draws=int(values.seed.eq(seed).sum()), matched_null_draws=len(scores),
                                gain=estimate(scores, gain)))
        macro = valid.groupby(["seed", "parent", "condition_id"])[gain].mean().groupby(level=[0, 1]).mean()
        parents.extend(dict(**keys, seed=int(seed), parent=parent, gain=float(value)) for (seed, parent), value in macro.items())
    return output, by_seed, pd.DataFrame(parents)


def assay(path):
    frame = pd.read_csv(path / "pairs.csv", keep_default_na=False).set_index("condition_id", verify_integrity=True)
    for field in ("treatment_samples", "correct_control_samples"):
        frame[field] = frame[field].map(lambda value: frozenset(json.loads(value)))
    with np.load(path / "arrays.npz", allow_pickle=False) as arrays:
        matrix = arrays["signed_response"]
    assert matrix.shape == (len(frame), 2000)
    assert np.isfinite(matrix).all() and frame.assay_time_hours.eq(24).all()
    return frame, matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-assay", type=Path, required=True)
    parser.add_argument("--independent-bank", type=Path, required=True)
    parser.add_argument("--gene-panel", type=Path, required=True, help="NPZ containing the ordered genes array")
    parser.add_argument("--hallmark-gmt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("generations", type=Path, nargs="+")
    args = parser.parse_args()
    with np.load(args.gene_panel, allow_pickle=False) as arrays:
        genes = arrays["genes"].tolist()
    program_members, masks = programs(genes, args.hallmark_gmt)
    dev, dev_data = assay(args.query_assay)
    bank, bank_data = assay(args.independent_bank)
    score = matches(dev, bank, dev_data, bank_data, masks)
    generated = pd.concat([pd.read_csv(path, keep_default_na=False) for path in args.generations], ignore_index=True)
    assert set(generated.control_type) <= {"correct", "whole_target_permutation"}
    assert not generated[["arm", "training_seed", "condition_id", "draw", "control_type"]].duplicated().any()
    assert generated.target_smiles.tolist() == dev.loc[generated.condition_id].canonical_smiles.tolist()
    assert generated.valid.eq(generated.canonical_generated_smiles.ne("").astype(int)).all()
    generated["seed"] = generated.training_seed
    coverage = [dict(**row, arm=draw.arm, seed=draw.seed, draw=draw.draw, control_type=draw.control_type)
                for draw in generated.itertuples(index=False)
                for row in score(draw.condition_id, draw.canonical_generated_smiles)]
    measured = pd.DataFrame(coverage).reindex(columns=["condition_id", "parent", "generated", "scope", "group", "arm",
        "seed", "draw", "control_type", "bank_conditions", "bank_samples", "null_parent_count", "null_conditions",
        *[f"{prefix}{name}" for prefix in ("", "null_", "gain_") for name in METRICS]])
    summary, seeds, parents = summarize(generated, measured, sorted(generated.arm.unique()), sorted(generated.seed.unique()))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    measured.to_csv(args.output_dir / "measured_draws.csv", index=False)
    parents.to_csv(args.output_dir / "parent_effects.csv", index=False)
    (args.output_dir / "summary.json").write_text(json.dumps({"pooled": summary, "per_seed": seeds}, default=int, indent=2) + "\n")
    (args.output_dir / "program_members.json").write_text(json.dumps(program_members, indent=2) + "\n")


if __name__ == "__main__":
    main()
