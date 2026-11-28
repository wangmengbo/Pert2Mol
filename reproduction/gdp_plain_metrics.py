"""Reproduce plain GDP property and candidate endpoints from generated rows."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

PROPERTY_ATTEMPTS = 1000


def property_scores(correct_rows, positions, references):
    from fcd import get_fcd
    from evaluation_metrics import calculate_distribution_metrics, calculate_drug_likeness_metrics, calculate_scaffold_metrics
    sample = correct_rows.iloc[positions]
    assert len(sample) == PROPERTY_ATTEMPTS
    valid = sample.loc[sample['valid'].eq(1), 'canonical_generated_smiles'].tolist()
    start = time.monotonic()
    fcd = float(get_fcd(references, valid, device='cpu')) if len(valid) > 1 else None
    if fcd is not None:
        assert np.isfinite(fcd), 'Nonfinite ChemNet distance'
    print(json.dumps(dict(chemnet_valid_samples=len(valid), fcd=fcd,
                          elapsed_seconds=round(time.monotonic() - start, 2))), flush=True)
    metrics = dict(fcd=fcd, property_validity=len(valid) / PROPERTY_ATTEMPTS,
                   property_valid_count=len(valid), unique_molecules=len(set(valid)))
    drug = calculate_drug_likeness_metrics(valid)
    for key in ('qed_mean', 'lipinski_compliant_fraction', 'drug_like_fraction',
                'mw_mean', 'mw_std', 'logp_mean', 'logp_std', 'tpsa_mean', 'tpsa_std'):
        metrics[key] = float(drug[key]) if valid else None
    scaffolds = calculate_scaffold_metrics(valid, references)
    metrics['unique_scaffolds'] = scaffolds['unique_scaffolds']
    divergence = calculate_distribution_metrics(valid, references)
    for key in ('mw_kl_div', 'logp_kl_div', 'tpsa_kl_div'):
        metrics[key] = float(divergence[key]) if valid else None
        assert metrics[key] is None or np.isfinite(metrics[key]), key
    return metrics


def main():
    # Imports stay in the metric command so --help remains available without ChemNet.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.input, keep_default_na=False).sort_values(['condition_id','draw','conditioning_mode'])
    assert len(frame) == 39*26*2 and frame.condition_id.nunique() == 39
    assert not frame.duplicated(['condition_id','draw','conditioning_mode']).any()
    correct = frame.loc[frame.conditioning_mode.eq('correct')]
    references = correct.drop_duplicates('condition_id').target_smiles.tolist()
    assert len(references) == len(set(references)) == 39
    rng = np.random.default_rng(20261127)
    positions = np.sort(rng.choice(len(correct), size=PROPERTY_ATTEMPTS, replace=False))
    result = property_scores(correct, positions, references)
    report = frame.loc[frame.draw.lt(16)].groupby(['conditioning_mode','condition_id']).agg(
        mean=('target_tanimoto','mean'), best=('target_tanimoto','max'))
    selected = frame.loc[frame.conditioning_mode.eq('correct') & frame.draw.lt(16) & frame.valid.eq(1)]
    result.update(all_attempt_tanimoto=float(report.loc['correct']['mean'].mean()),
        valid_only_tanimoto=float(selected.target_tanimoto.mean()) if len(selected) else None,
        best_of_16=float(report.loc['correct'].best.mean()), hits_at_0_30=int(report.loc['correct'].best.ge(.30).sum()),
        correct_minus_shuffled=float((report.loc['correct']['mean']-report.loc['shuffled']['mean']).mean()))
    args.output.write_text(json.dumps(result, indent=2, default=int) + "\n")


if __name__ == '__main__':
    main()
