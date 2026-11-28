"""Prepare ordered Way RNA/CP arrays from a frozen roster and numeric wells."""
import argparse
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd

FIT = 'fit'
RNA_ASSAY = 'RNA_24h'
CLIP = 10
CP_FEATURE = re.compile(r"^(Cells|Cytoplasm|Nuclei)_([A-Za-z]+)_.+")


def aggregate(values, treatments, controls):
    """Match the established Way aggregation: plate controls weighted by treated replicates."""
    treatment = values.loc[treatments.measurement_id]
    keys = pd.MultiIndex.from_frame(treatments[["role", "condition_id"]])
    plate_control = values.loc[controls.measurement_id].groupby(controls.plate.to_numpy()).mean()
    assert treatments.plate.isin(plate_control.index).all()
    control = plate_control.loc[treatments.plate]
    t, c = [block.set_axis(keys).groupby(level=[0, 1]).mean() for block in (treatment, control)]
    assert t.axes[0].equals(c.axes[0])
    return t, c

def fit_features(values, treatments, controls, assay):
    fit_t = treatments.loc[treatments.role.eq(FIT)]
    fit_c = controls.loc[controls.plate.isin(fit_t.plate)]
    assert len(fit_t) and len(fit_c)
    fit_ids = sorted(set(fit_t.measurement_id) | set(fit_c.measurement_id))
    finite = np.isfinite(values.loc[fit_ids].to_numpy(dtype=float)).all(axis=0)
    fit_values = values.loc[:, finite]
    _, c = aggregate(fit_values, fit_t, fit_c)
    mu, std = c.mean().to_numpy(), c.std(ddof=0).to_numpy()
    positive = np.isfinite(std) & (std > 0)
    mask = pd.DataFrame(dict(name=values.columns, finite_fit_wells=finite))
    mask["keep"] = mask.name.isin(c.columns[positive])
    if assay == RNA_ASSAY:
        assert finite.all() and positive.all(), "The fixed 978 L1000 genes must be usable"
    assert mask.keep.sum() > 0
    audit = dict(candidate_features=len(values.columns), finite_features=int(finite.sum()),
                 positive_variance_features=int(positive.sum()), fitting_treatment_wells=len(fit_t),
                 required_fitting_vehicle_wells=len(fit_c), fitting_vehicle_plates=fit_c.plate.nunique())
    return list(c.columns[positive]), mu[positive], std[positive], mask, audit

def transforms(values, treatments, controls, names, mu, sd, keys):
    raw = values[names].to_numpy(dtype=np.float64)
    finite = np.isfinite(raw)
    imputed = int((~finite).sum())
    raw = np.where(finite, raw, mu)
    clean = pd.DataFrame(raw, index=values.index, columns=names)
    blocks = aggregate(clean, treatments, controls)
    result = [np.clip((block.loc[keys].to_numpy() - mu) / sd, -CLIP, CLIP).astype(np.float32) for block in blocks]
    assert all(np.isfinite(block).all() and len(block) == len(keys) for block in result)
    return result, imputed

def groups(names):
    parsed = [CP_FEATURE.fullmatch(name).groups() for name in names]
    table = pd.DataFrame(parsed, columns=["compartment", "category"])
    table.insert(0, "name", names)
    table.insert(0, "index", range(len(names)))
    table["group"] = table.compartment + "_" + table.category
    table["group_id"] = table.group.map({name: idx for idx, name in enumerate(sorted(table.group.unique()))})
    return table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('pairs', 'eval-manifest', 'rna-values', 'rna-treated', 'rna-controls',
                 'cp-values', 'cp-treated', 'cp-controls', 'fit-scaling', 'molecular-cache', 'output-dir'):
        cli.add_argument('--' + name, type=Path, required=name not in ('fit-scaling', 'molecular-cache'))
    args = cli.parse_args()
    if (args.fit_scaling is None) == (args.molecular_cache is None):
        cli.error('Provide a molecular cache for fitting, or the frozen fit scaling for evaluation')
    fit = args.fit_scaling is None
    columns = pd.read_csv(args.pairs, keep_default_na=False)
    assert columns.condition_id.is_unique
    assert columns.control_row.tolist() == list(range(len(columns)))
    roles = columns['preprocess_role']
    if fit:
        assert set(roles) == {'fit', 'inner'}
        assert columns.loc[roles.eq('fit')].canonical_smiles.nunique() == 713
    else:
        assert 'fit' not in set(roles)
    keys = pd.MultiIndex.from_arrays([roles, columns.condition_id])
    frozen, tensors = {}, {}
    if not fit:
        with np.load(args.fit_scaling, allow_pickle=False) as files:
            frozen = {key: files[key] for key in files.files}
    for prefix, assay in [('rna', RNA_ASSAY), ('cp', 'CP_48h')]:
        values = pd.read_csv(getattr(args, prefix + '_values')).set_index('measurement_id', verify_integrity=True)
        treated = pd.read_csv(getattr(args, prefix + '_treated'))
        control = pd.read_csv(getattr(args, prefix + '_controls'))
        assert len(treated) and len(control)
        assert set(zip(treated.role, treated.condition_id)) == set(keys)
        assert set(treated.measurement_id).isdisjoint(control.measurement_id)
        names = [f'{prefix}_{key}' for key in ('names', 'mean', 'std')]
        if fit:
            features, mu, sd, _, _ = fit_features(values, treated, control, assay)
            frozen.update({key: np.asarray(data) for key, data in zip(names, (features, mu, sd), strict=True)})
        else:
            features, mu, sd = (frozen[key] for key in names)
        arrays, _ = transforms(values, treated, control, list(features), mu, sd, keys)
        tag = '' if prefix == 'rna' else 'cp_'
        tensors[tag + 'treatment'], tensors[tag + 'control'] = arrays
    assert tensors['treatment'].shape == (len(keys), 978)
    cp_groups = groups(list(frozen['cp_names']))
    destination = args.output_dir
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.pairs, destination / 'pairs.csv')
    shutil.copyfile(args.eval_manifest, destination / 'eval_manifest.csv')
    if fit:
        np.savez(destination / 'fit_only_scaling.npz', **frozen)
        shutil.copyfile(args.molecular_cache, destination / 'molecules.pt')
    np.savez_compressed(destination / 'arrays.npz', **tensors)
    cp_groups.to_csv(destination / 'cp_feature_groups.csv', index=False)
    info = dict(n_features=len(cp_groups), groups=cp_groups.group.nunique(), fit_only_scaling=True)
    (destination / 'image_config.json').write_text(json.dumps(info, indent=2, default=int) + "\n")
    (destination / 'preparation.json').write_text(json.dumps({'compound_heldout': True}, indent=2) + "\n")


if __name__ == '__main__':
    main()
