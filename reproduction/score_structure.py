"""Score a published generation roster using its compound-macro protocol."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
from statistics import fmean

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=100_000)
def fingerprint(smiles):
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    if molecule is None or not molecule.GetNumAtoms():
        return None
    return MORGAN.GetFingerprint(molecule)


def score_rows(rows, protocol, draws):
    groups = defaultdict(dict)
    identities = {}
    for row in rows:
        if row['conditioning_mode'] != 'correct':
            continue
        if protocol == 'gdp':
            compound, seed = row['target_compound'], int(row['seed'])
        else:
            compound, seed = row['compound'], int(row['training_seed'])
        condition, target = row['condition_id'], row['target_smiles']
        key = compound, seed, condition
        previous = identities.setdefault(key, target)
        if previous != target:
            raise ValueError(f'Conflicting target identities for {key}')
        smiles_key = 'generated_smiles' if protocol == 'gdp' else 'canonical_generated_smiles'
        generated_fp = fingerprint(row[smiles_key])
        target_fp = fingerprint(target)
        if target_fp is None:
            raise ValueError(f'Invalid target SMILES for {key}')
        valid = generated_fp is not None
        sim = float(DataStructs.TanimotoSimilarity(generated_fp, target_fp)) if valid else 0.
        draw = int(row['draw'])
        if draw in groups[key]:
            raise ValueError(f'Duplicate draw for {key}: {draw}')
        groups[key][draw] = (sim, valid)

    if not groups:
        raise ValueError('No correct-conditioning records')
    compound_seeds = defaultdict(list)
    for (compound, seed, condition), scores in groups.items():
        if set(scores) != set(range(draws)):
            raise ValueError(f'Wrong draw roster for {(compound, seed, condition)}')
        similarities = [similarity for similarity, _ in scores.values()]
        valid = [similarity for similarity, accepted in scores.values() if accepted]
        compound_seeds[compound, seed].append({
            'all_attempt_tanimoto': fmean(similarities),
            'validity': len(valid) / draws,
            'valid_only_tanimoto': fmean(valid) if valid else None,
            'best_of_n': max(similarities),
            'hit_at_0_30': float(max(similarities) >= .30),
        })

    if protocol == 'way' and any(len(conditions) != 1 for conditions in compound_seeds.values()):
        raise ValueError('Each Way parent/seed must have one query condition')
    by_compound = defaultdict(list)
    for (compound, seed), conditions in compound_seeds.items():
        by_compound[compound].append((seed, average_metrics(conditions)))
    if len({tuple(sorted(seed for seed, _ in values)) for values in by_compound.values()}) != 1:
        raise ValueError('Seed rosters differ across compounds')
    estimates = {compound: average_metrics([stats for _, stats in values]) for compound, values in by_compound.items()}
    return {**average_metrics(estimates.values()), 'compounds': len(estimates),
            'covered_valid_only_compounds': sum(stats['valid_only_tanimoto'] is not None for stats in estimates.values()),
            'candidate_attempts': len(groups) * draws, 'query_seed_count': len(groups),
            'valid_only_coverage_by_seed': {
                str(seed): sum(any(x['valid_only_tanimoto'] is not None for x in values)
                               for (compound, s), values in compound_seeds.items() if s == seed)
                for seed in sorted({seed for _, seed in compound_seeds})
            }}


def average_metrics(items):
    items = list(items)
    columns = {key: [row[key] for row in items if row[key] is not None] for key in items[0]}
    return {key: fmean(values) if values else None for key, values in columns.items()}


def read_records(paths):
    for path in paths:
        with path.open(newline='') as stream:
            yield from csv.DictReader(stream)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--protocol', choices=('gdp', 'way'), required=True)
    cli.add_argument('--draws', type=int, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('input', type=Path, nargs='+', help='Generated CSVs from one representation and cohort')
    args = cli.parse_args()
    result = score_rows(read_records(args.input), args.protocol, args.draws)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
