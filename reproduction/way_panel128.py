"""Re-score the Way 128-parent development panel from saved candidate draws."""

import argparse
from functools import lru_cache
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs

from .score_structure import fingerprint


ARMS = ('treatment', 'difference_input', 'concat', 'paired_interaction')
REFERENCES = ('ref_random_library', 'ref_profile_top16_rna', 'ref_profile_top16_cp')
MODES = ('correct', 'whole_target_permutation')
SEEDS = (1, 2, 3)
SMILES = 'canonical_generated_smiles'
METRICS = ['target_tanimoto', 'valid_only_tanimoto', 'best_of_n', 'query_hit',
           'validity', 'valid_candidates', 'unique_valid_candidates']
GROUP = ['arm', 'seed', 'conditioning_mode', 'draws']
TRIAL = ['condition_id', 'conditioning_mode', 'draw']
TRIAL_FIELDS = [*TRIAL, 'parent', 'target_smiles', 'donor_condition_id', 'noise_seed']


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, dtype={
        'condition_id': str, 'compound': str, 'parent': str, 'donor_condition_id': str,
    })


@lru_cache(maxsize=100_000)
def canonical_smiles(smiles):
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(molecule, canonical=True) if molecule and molecule.GetNumAtoms() else ''


def score_queries(records, draws):
    records = records.copy()
    records[SMILES] = records[SMILES].map(canonical_smiles)
    records['valid'] = records[SMILES].ne('')
    similarities = []
    for candidate, target in zip(records[SMILES], records.target_smiles, strict=True):
        target_fp = fingerprint(canonical_smiles(target))
        assert target_fp is not None, 'Invalid target molecule'
        similarities.append(float(DataStructs.TanimotoSimilarity(fingerprint(candidate), target_fp))
                            if candidate else 0.0)
    records['target_tanimoto'] = similarities
    keys = ['arm', 'seed', 'conditioning_mode', 'condition_id']
    assert not records.duplicated([*keys, 'draw']).any(), 'Duplicate candidate draw'
    assert set(records.draw) == set(range(draws)), 'Unexpected draw indices'
    groups = records.groupby(keys)
    assert groups.size().eq(draws).all(), 'Incomplete candidate budget'
    assert groups.parent.nunique().eq(1).all(), 'Multiple parents for one query'
    valid = records.loc[records.valid].groupby(keys)
    scores = groups.agg(parent=('parent', 'first'), target_tanimoto=('target_tanimoto', 'mean'),
                        best_of_n=('target_tanimoto', 'max'), validity=('valid', 'mean'),
                        valid_candidates=('valid', 'sum'))
    scores['unique_valid_candidates'] = valid[SMILES].nunique().reindex(scores.index, fill_value=0)
    scores['valid_only_tanimoto'] = valid.target_tanimoto.mean()
    return scores.assign(query_hit=scores.best_of_n.ge(0.30).astype(int), draws=draws).reset_index()


def validate_generated(records, parent_count, draws):
    assert set(records.arm) == set(ARMS) and set(records.seed) == set(SEEDS), 'Wrong arm or seed roster'
    assert len(records) == len(ARMS) * len(SEEDS) * parent_count * len(MODES) * draws, 'Wrong trial count'
    queries = records[['condition_id', 'parent', 'target_smiles']].drop_duplicates().set_index('condition_id').sort_index()
    assert queries.index.is_unique and len(queries) == queries.parent.nunique() == parent_count
    assert queries.parent.ne('').all() and not (queries.index == '').any(), 'Missing query or parent ID'
    groups = records.groupby(['arm', 'seed'])
    assert groups.ngroups == len(ARMS) * len(SEEDS), 'Missing arm/seed combinations'
    first = None
    for _, group in groups:
        trials = group[TRIAL_FIELDS].sort_values(TRIAL).reset_index(drop=True)
        if first is None:
            first = trials
        assert first.equals(trials), 'Candidate trials differ across fits or arms'
    expected = pd.MultiIndex.from_product([queries.index, MODES, range(draws)])
    observed = pd.MultiIndex.from_frame(first[TRIAL])
    assert observed.is_unique and set(observed) == set(expected), 'Wrong paired trial roster'
    correct = first.loc[first.conditioning_mode.eq(MODES[0])].set_index(['condition_id', 'draw'])
    donor = first.loc[first.conditioning_mode.eq(MODES[1])].set_index(['condition_id', 'draw'])
    assert correct.noise_seed.equals(donor.noise_seed), 'Noise must be paired by query and draw'
    assert correct.donor_condition_id.eq(correct.index.get_level_values('condition_id')).all()
    assert donor.donor_condition_id.isin(queries.index).all()
    assert donor.donor_condition_id.ne(donor.index.get_level_values('condition_id')).all()
    assert donor.groupby(level='condition_id').donor_condition_id.nunique().eq(1).all()
    assert donor.donor_condition_id.nunique() == parent_count, 'Donor map must be a permutation'
    return queries


def top_parents(fit_profiles, target_profiles, fit, draws):
    assert np.isfinite(fit_profiles).all() and np.isfinite(target_profiles).all(), 'Nonfinite profiles'
    fit_norm = np.linalg.norm(fit_profiles, axis=1)
    target_norm = np.linalg.norm(target_profiles, axis=1)
    assert (target_norm > 0).all(), 'Zero-norm target profile'
    eligible = np.flatnonzero(fit_norm > 0)
    parents = fit.parent.to_numpy()
    smiles = fit.canonical_smiles.to_numpy()
    assert len(set(parents[eligible])) >= draws, 'Insufficient nonzero fit-parent profiles'
    similarity = (target_profiles / target_norm[:, None]) @ (fit_profiles[eligible] / fit_norm[eligible, None]).T
    for rank in np.argsort(-similarity, axis=1, kind='stable'):
        unique = {}
        for row in eligible[rank]:
            unique.setdefault(parents[row], smiles[row])
            if len(unique) == draws:
                break
        yield list(unique.values())


def build_references(queries, pairs, profiles, draws, fit_parent_count):
    pairs = pairs.assign(array_row=range(len(pairs))).set_index('condition_id', verify_integrity=True)
    fit = pairs.loc[pairs.split.eq('train')]
    held = pairs.loc[queries.index]
    assert held.split.eq('val').all() and set(held.parent).isdisjoint(fit.parent)
    assert held.parent.equals(queries.parent) and held.canonical_smiles.equals(queries.target_smiles)
    library = fit.drop_duplicates('parent').canonical_smiles.tolist()
    assert len(library) == fit_parent_count and fit.parent.ne('').all(), 'Wrong fitting roster'
    random = [np.random.default_rng(crc32(cid.encode())).integers(len(library), size=draws) for cid in queries.index]
    candidates = {REFERENCES[0]: [[library[index] for index in indices] for indices in random]}
    for arm, prefix in zip(REFERENCES[1:], ('', 'cp_'), strict=True):
        treatment, control = (profiles[prefix + name] for name in ('treatment', 'control'))
        assert treatment.ndim == control.ndim == 2 and treatment.shape[1] == control.shape[1]
        assert len(treatment) == len(pairs) and pairs.control_row.between(0, len(control) - 1).all()
        candidates[arm] = list(top_parents(treatment[fit.array_row] - control[fit.control_row],
                                           treatment[held.array_row] - control[held.control_row], fit, draws))
    return pd.DataFrame([dict(arm=arm, condition_id=cid, parent=row.parent, draw=draw, **{SMILES: candidate})
                         for arm, groups in candidates.items()
                         for (cid, row), selection in zip(queries.iterrows(), groups, strict=True)
                         for draw, candidate in enumerate(selection)])


def describe(frame, **labels):
    for metric in METRICS:
        values = frame[metric].dropna().sort_index().to_numpy(dtype=float)
        assert np.isfinite(values).all(), 'Nonfinite metric'
        mean = lower = upper = None
        if len(values):
            indices = np.random.default_rng(20261124).integers(len(values), size=(10_000, len(values)))
            lower, upper = np.quantile(values[indices].mean(axis=1), (0.025, 0.975))
            mean = values.mean()
        yield dict(**labels, metric=metric, mean=mean, lower=lower, upper=upper, parents=len(values))


def summarize(query_scores):
    parents = query_scores.groupby([*GROUP, 'parent'], as_index=False)[METRICS].mean()
    fits = parents.loc[parents.seed.ne('reference')]
    pooled = fits.groupby(['arm', 'conditioning_mode', 'draws', 'parent'], as_index=False)[METRICS].mean()
    parents = pd.concat([parents, pooled.assign(seed='pooled')], ignore_index=True)
    references = {arm: rows.set_index('parent')[METRICS].sort_index()
                  for arm, rows in parents.loc[parents.seed.eq('reference')].groupby('arm')}
    estimates = [result for group, rows in parents.groupby(GROUP)
                 for result in describe(rows.set_index('parent'), **dict(zip(GROUP, group, strict=True)))]
    contrasts = []
    for (arm, seed), rows in parents.loc[parents.seed.ne('reference')].groupby(['arm', 'seed']):
        current = rows.set_index(['conditioning_mode', 'parent'])[METRICS]
        correct, donor = (current.loc[mode].sort_index() for mode in MODES)
        assert correct.index.equals(donor.index)
        contrasts.extend(describe(correct - donor, arm=arm, seed=seed, contrast='correct_minus_permuted'))
    for seed, rows in parents.loc[parents.conditioning_mode.eq(MODES[0])].groupby('seed'):
        current = rows.set_index(['arm', 'parent'])[METRICS].sort_index()
        paired = current.loc[ARMS[-1]]
        for arm, other in {**{arm: current.loc[arm] for arm in ARMS[:-1]}, **references}.items():
            assert paired.index.equals(other.index)
            contrasts.extend(describe(paired - other, arm=ARMS[-1], seed=seed, contrast='correct_minus_' + arm))
    return parents, pd.DataFrame(estimates), pd.DataFrame(contrasts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument('--references', type=Path, help='Saved reference draws CSV')
    source.add_argument('--fit-pairs', type=Path, help='Ordered pairs.csv including fitting and development rows')
    cli.add_argument('--profiles', type=Path, help='Fit-standardized arrays.npz aligned with --fit-pairs')
    cli.add_argument('--output-dir', type=Path, required=True, help='New directory for scores and provenance inputs')
    cli.add_argument('--parents', type=int, default=128)
    cli.add_argument('--fit-parents', type=int, default=713)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('generated', type=Path, nargs='+', help='Saved production CSVs across all arms and seeds')
    args = cli.parse_args()
    if bool(args.profiles) != bool(args.fit_pairs):
        cli.error('--profiles and --fit-pairs must be used together')
    assert args.parents > 1 and args.fit_parents >= args.draws > 0, 'Invalid roster size or draw budget'

    generated = pd.concat([read_csv(path) for path in args.generated], ignore_index=True)
    generated = generated.rename(columns={'representation': 'arm', 'training_seed': 'seed', 'compound': 'parent'})
    queries = validate_generated(generated, args.parents, args.draws)
    if args.references:
        reference = read_csv(args.references)
    else:
        with np.load(args.profiles, allow_pickle=False) as profiles:
            reference = build_references(queries, read_csv(args.fit_pairs), profiles, args.draws, args.fit_parents)
    assert set(reference.arm) == set(REFERENCES) and len(reference) == len(REFERENCES) * args.parents * args.draws
    assert reference.condition_id.map(queries.parent).equals(reference.parent), 'Reference query/parent map differs'
    reference = reference.assign(seed='reference', conditioning_mode='reference',
                                 target_smiles=reference.condition_id.map(queries.target_smiles))
    assert reference[SMILES].map(canonical_smiles).ne('').all(), 'Library references must be valid molecules'
    scores = pd.concat([score_queries(generated.assign(seed=generated.seed.astype(str)), args.draws),
                        score_queries(reference, args.draws)], ignore_index=True)
    parents, estimates, contrasts = summarize(scores)
    args.output_dir.mkdir()
    for name, frame in [('parent_scores', parents), ('estimates', estimates),
                        ('paired_contrasts', contrasts), ('reference_draws', reference)]:
        frame.to_csv(args.output_dir / f'{name}.csv', index=False)


if __name__ == '__main__':
    main()
