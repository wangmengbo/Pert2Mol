"""Independent GDP data pipeline for compound-held-out revision experiments.

The ``manifest`` command reads CSVs and H5AD metadata only. Expression data is
read exclusively by ``prepare-arrays``, intended for a scheduled compute job.
All splits use canonical molecular identities before supervised training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GDP = ROOT / 'data/gdp'
DEFAULT_DRUGS = DEFAULT_GDP / 'chemistry/complete_drug_data.csv'
CONDITION_KEYS = ['compound', 'cell_line', 'dose', 'time']
SCHEMA_VERSION = 1


def _hash(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def _number(value):
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f'Non-finite dose/time: {value!r}')
    return round(number, 10)


def _read_h5_column(group, name):
    obj = group[name]
    if isinstance(obj, h5py.Dataset):
        values = obj[:]
    else:
        categories, codes = obj['categories'][:], obj['codes'][:]
        values = [categories[code] if code >= 0 else None for code in codes]
    return [value.decode() if isinstance(value, bytes) else value for value in values]


def read_h5_metadata(path):
    """Return obs and ordered gene names without reading expression X."""
    with h5py.File(path, 'r') as handle:
        group = handle['obs']
        index_key = group.attrs['_index']
        if isinstance(index_key, bytes):
            index_key = index_key.decode()
        ids = list(map(str, _read_h5_column(group, index_key)))
        if len(ids) != len(set(ids)):
            raise ValueError('H5AD sample IDs must be unique.')
        obs = pd.DataFrame({'sample_id': ids, 'x_row': np.arange(len(ids))})
        for name in ['compound', 'cell_line']:
            if name in group:
                obs[name] = _read_h5_column(group, name)
        var_key = handle['var'].attrs['_index']
        if isinstance(var_key, bytes):
            var_key = var_key.decode()
        genes = list(map(str, _read_h5_column(handle['var'], var_key)))
    if len(genes) != len(set(genes)):
        raise ValueError('Gene names must be unique for a fixed ordered feature contract.')
    return obs, genes


def canonical_smiles(value):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(value))
    if mol is None:
        raise ValueError(f'Cannot canonicalize SMILES: {value!r}')
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def make_compound_splits(compounds, drug_table, n_folds=5, seed=42, val_groups=4):
    """Group aliases with identical canonical isomeric SMILES in every fold."""
    rows = []
    for compound in sorted(compounds):
        found = drug_table.loc[drug_table.compound == compound, 'canonical_smiles'].dropna()
        identities = {canonical_smiles(value) for value in found}
        if len(identities) != 1:
            raise ValueError(f'{compound}: expected one molecular identity; found {len(identities)}.')
        smiles = identities.pop()
        rows.append({'compound': compound, 'canonical_smiles': smiles,
                     'chemical_id': _hash(smiles)[:20]})
    base = pd.DataFrame(rows)
    groups = np.array(sorted(base.chemical_id.unique()), dtype=object)
    if n_folds < 3 or len(groups) < n_folds + val_groups + 1:
        raise ValueError('Insufficient chemical groups for nonempty train/val/test splits.')
    labels = {identity: idx for idx, identity in enumerate(sorted(groups))}
    base['drug_label'] = base.chemical_id.map(labels)
    shuffled = np.random.default_rng(seed).permutation(groups)
    buckets = np.array_split(shuffled, n_folds)
    output = []
    for fold in range(n_folds):
        test = set(buckets[fold])
        remaining = np.array(sorted(set(groups) - test), dtype=object)
        val = set(np.random.default_rng(seed + 1009 * (fold + 1)).permutation(remaining)[:val_groups])
        frame = base.copy()
        frame['fold'] = fold
        frame['split'] = frame.chemical_id.map(lambda identity: 'test' if identity in test else 'val' if identity in val else 'train')
        output.append(frame)
    return pd.concat(output, ignore_index=True)


def _metadata(path):
    frame = pd.read_csv(path, dtype={'sample_id': str, 'json_key': str})
    frame = frame.rename(columns={'compound_concentration_in_uM': 'dose', 'timepoint': 'time'})
    missing_dose = frame.dose.isna()
    if (missing_dose & ~frame.compound.eq('DMSO')).any():
        raise ValueError('A treatment has missing dose metadata.')
    frame.loc[~missing_dose, 'dose'] = frame.loc[~missing_dose, 'dose'].map(_number)
    frame['time'] = frame.time.map(_number)
    frame['plate'] = frame.container_id.astype(str)
    frame['well_id'] = frame[['plate', 'row_id', 'column_id']].astype(str).agg(':'.join, axis=1)
    return frame


def _image_id(paths):
    first = str(paths).split('|')[0]
    match = re.search(r'/c(\d+)/(\d+)\.s(\d+)_w', first)
    if not match:
        raise ValueError(f'Cannot recover GDP image identity from {first!r}')
    return f'{match[1]}.{match[2]}.s{match[3]}'


def match_controls(treatments, controls, id_column, seed):
    """Prefer cell+time+plate, explicitly fall back to cell+time, never cell only."""
    if controls.empty:
        raise ValueError('No DMSO controls available.')
    exact = {key: group.sort_values(id_column) for key, group in controls.groupby(['cell_line', 'time', 'plate'])}
    fallback = {key: group.sort_values(id_column) for key, group in controls.groupby(['cell_line', 'time'])}
    output = {}
    for _, treatment in treatments.drop_duplicates(id_column).iterrows():
        key = (treatment.cell_line, treatment.time, treatment.plate)
        pool = exact.get(key)
        rule = 'cell_line+time+plate'
        if pool is None:
            pool = fallback.get(key[:2])
            rule = 'cell_line+time (no same-plate DMSO in available manifest)'
        if pool is None or pool.empty:
            raise ValueError(f'No time-matched DMSO for {id_column}={treatment[id_column]}: {key}.')
        # Identity-derived choice stays stable after filtering or reordering.
        position = int(_hash(f'{seed}|{id_column}|{treatment[id_column]}'), 16) % len(pool)
        selected = pool.iloc[position]
        output[str(treatment[id_column])] = (str(selected[id_column]), rule)
    return output


def _file_record(path, checksum=False):
    path = Path(path).resolve()
    out = {'path': str(path), 'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
    if checksum:
        out['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def build_manifests(output_dir, rna_metadata=DEFAULT_GDP / 'processed_data/GDPx1x2_metadata.csv',
                    image_metadata=DEFAULT_GDP / 'GDPx3/metadata_updated.csv',
                    h5ad=DEFAULT_GDP / 'processed_data/GDPx1x2.h5ad',
                    image_manifest=DEFAULT_GDP / 'processed_data/image_manifest.csv',
                    drug_table=DEFAULT_DRUGS, n_folds=5, seed=42, val_groups=4,
                    expected_compounds=39):
    """Build strict pairs and split files, without reading /X or any TIFF."""
    output_dir = Path(output_dir)
    rna, image = _metadata(rna_metadata), _metadata(image_metadata)
    h5_obs, genes = read_h5_metadata(h5ad)
    rna = rna.merge(h5_obs, on='sample_id', suffixes=('', '_h5'), validate='one_to_one')
    if len(rna) != len(h5_obs):
        raise ValueError('RNA CSV and H5AD sample IDs are not a complete one-to-one match.')
    for column in ['compound', 'cell_line']:
        if f'{column}_h5' in rna and not rna[column].equals(rna[f'{column}_h5']):
            raise ValueError(f'RNA CSV/H5AD disagreement in {column}.')
    shared = (set(rna.compound) & set(image.compound)) - {'DMSO'}
    if expected_compounds is not None and len(shared) != expected_compounds:
        raise ValueError(f'Expected {expected_compounds} shared compounds; found {len(shared)}.')
    compounds = make_compound_splits(shared, pd.read_csv(drug_table), n_folds, seed, val_groups)
    identity = compounds[compounds.fold == 0].drop(columns=['fold', 'split'])

    manifest = pd.read_csv(image_manifest)
    manifest['image_id'] = manifest.file_path.map(_image_id)
    if manifest.image_id.duplicated().any():
        raise ValueError('Image manifest has duplicate image identities.')
    image = image.drop_duplicates('json_key').rename(columns={'json_key': 'image_id'})
    # Source imaging metadata defines the actual dose/time. Manifest supplies paths.
    image = image.merge(manifest[['image_id', 'file_path']], on='image_id', validate='one_to_one')
    if len(image) != len(manifest):
        raise ValueError('Some image-manifest IDs are absent from imaging metadata.')
    image = image[image.compound.isin(shared | {'DMSO'})].copy()
    treatments_rna = rna[rna.compound.isin(shared)].copy()
    treatments_image = image[image.compound.isin(shared)].copy()
    rna_columns = CONDITION_KEYS + ['sample_id', 'x_row', 'plate', 'well_id']
    image_columns = CONDITION_KEYS + ['image_id', 'plate', 'well_id']
    pairs = treatments_rna[rna_columns].merge(treatments_image[image_columns], on=CONDITION_KEYS,
                                               suffixes=('_rna', '_image'), validate='many_to_many')
    pairs = pairs.drop_duplicates(['sample_id', 'image_id']).sort_values(CONDITION_KEYS + ['sample_id', 'image_id']).reset_index(drop=True)
    if set(pairs.compound) != shared:
        raise ValueError(f'Compounds lack strict pairs: {sorted(shared - set(pairs.compound))}')
    pairs = pairs.merge(identity, on='compound', validate='many_to_one')
    pairs['condition_id'] = pairs.apply(lambda row: _hash(json.dumps([row.chemical_id, row.cell_line, row.dose, row.time]))[:20], axis=1)
    condition_labels = {key: i for i, key in enumerate(sorted(pairs.condition_id.unique()))}
    pairs['condition_label'] = pairs.condition_id.map(condition_labels)
    pairs['pair_id'] = pairs.apply(lambda row: _hash(f'{row.sample_id}|{row.image_id}')[:20], axis=1)

    used_rna = treatments_rna[treatments_rna.sample_id.isin(pairs.sample_id)]
    used_image = treatments_image[treatments_image.image_id.isin(pairs.image_id)]
    rna_controls = rna[rna.compound.eq('DMSO')]
    image_controls = image[image.compound.eq('DMSO')]
    rna_matches = match_controls(used_rna, rna_controls, 'sample_id', seed)
    image_matches = match_controls(used_image, image_controls, 'image_id', seed)
    pairs['control_rna_sample_id'] = pairs.sample_id.map(lambda value: rna_matches[str(value)][0])
    pairs['rna_control_match'] = pairs.sample_id.map(lambda value: rna_matches[str(value)][1])
    pairs['control_image_id'] = pairs.image_id.map(lambda value: image_matches[str(value)][0])
    pairs['image_control_match'] = pairs.image_id.map(lambda value: image_matches[str(value)][1])
    row_lookup = rna.set_index('sample_id').x_row
    pairs['control_rna_row'] = pairs.control_rna_sample_id.map(row_lookup)
    pairs = pairs.rename(columns={'sample_id': 'rna_sample_id', 'x_row': 'rna_row',
                                  'well_id_image': 'image_well_id', 'well_id_rna': 'rna_well_id'})
    rna_ids = set(pairs.rna_sample_id) | set(pairs.control_rna_sample_id)
    image_ids = set(pairs.image_id) | set(pairs.control_image_id)
    rna_export = rna[rna.sample_id.isin(rna_ids)][['sample_id', 'x_row'] + CONDITION_KEYS + ['plate', 'well_id']].copy()
    rna_export['is_control'] = rna_export.compound.eq('DMSO')
    image_export = image[image.image_id.isin(image_ids)][['image_id', 'file_path'] + CONDITION_KEYS + ['plate', 'well_id']].copy()
    image_export['is_control'] = image_export.compound.eq('DMSO')

    fold_summary = []
    for fold in range(n_folds):
        assignment = compounds[compounds.fold == fold].set_index('compound')['split']
        split_pairs = {name: pairs[pairs.compound.map(assignment) == name] for name in ['train', 'val', 'test']}
        for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            for key in ['chemical_id', 'rna_sample_id', 'image_id', 'image_well_id']:
                if set(split_pairs[left][key]) & set(split_pairs[right][key]):
                    raise ValueError(f'Fold {fold} has treatment {key} overlap: {left}/{right}.')
        for name, frame in split_pairs.items():
            fold_summary.append({'fold': fold, 'split': name, 'compounds': int(frame.compound.nunique()),
                                 'chemical_groups': int(frame.chemical_id.nunique()), 'pairs': len(frame),
                                 'conditions': int(frame.condition_id.nunique()),
                                 'rna_samples': int(frame.rna_sample_id.nunique()),
                                 'image_wells': int(frame.image_well_id.nunique())})
    config = {
        'schema_version': SCHEMA_VERSION, 'seed': seed, 'n_folds': n_folds, 'val_groups': val_groups,
        'h5ad': _file_record(h5ad), 'h5ad_gene_count': len(genes), 'h5ad_gene_order_sha256': _hash(json.dumps(genes)),
        'sources': {name: _file_record(path, checksum=True) for name, path in
                    [('rna_metadata', rna_metadata), ('image_metadata', image_metadata),
                     ('image_manifest', image_manifest), ('drug_table', drug_table)]},
        'chemical_identity': 'RDKit canonical isomeric SMILES; identical chemical identities share all splits. Salts and stereochemistry are retained.',
        'split_policy': 'Five group-held-out test buckets; four independent validation chemical groups sampled from the remaining groups per fold; all other groups train.',
        'pairing_policy': 'Exact compound/cell_line/dose/time in original assay metadata, including A549; unique RNA sample/image field pairs.',
        'control_policy': 'DMSO compound name defines controls. Prefer same cell_line+time+plate within each assay; explicit cell_line+time fallback only when same-plate DMSO absent. A fixed identity-derived control is assigned before training.',
        'control_sharing': 'Unlabeled DMSO references may be shared across compound splits; held-out treated samples never fit preprocessing or supervised encoders.',
        'hvg_policy': 'Train-split treatment rows and their assigned DMSO rows only; library normalization target_sum=1e4, log1p, scanpy seurat HVG; preserve original gene order. Fit separately per fold.',
        'coverage': {'shared_compounds': len(shared), 'strict_compounds': int(pairs.compound.nunique()),
                     'strict_pairs': len(pairs), 'unique_conditions': int(pairs.condition_id.nunique()),
                     'by_cell_line': pairs.groupby('cell_line').agg(pairs=('pair_id', 'size'), compounds=('compound', 'nunique'), conditions=('condition_id', 'nunique')).reset_index().to_dict('records'),
                     'a549_policy': 'Exact doses retain 25 of the 39 compounds in A549; all 39 remain covered in each of the other two cell lines.',
                     'rna_control_rules': pairs[['rna_sample_id', 'rna_control_match']].drop_duplicates().rna_control_match.value_counts().to_dict(),
                     'image_control_rules': pairs[['image_id', 'image_control_match']].drop_duplicates().image_control_match.value_counts().to_dict()},
        'fold_summary': fold_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in [('compounds.csv', compounds), ('pairs.csv', pairs),
                            ('rna_samples.csv', rna_export), ('images.csv', image_export)]:
        frame.to_csv(output_dir / filename, index=False)
    config['manifest_sha256'] = {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                                  for name in ['compounds.csv', 'pairs.csv', 'rna_samples.csv', 'images.csv']}
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    return config


def load_split_pairs(manifest_dir, fold, split):
    if split not in {'train', 'val', 'test'}:
        raise ValueError('split must be train, val or test.')
    manifest_dir = Path(manifest_dir)
    assignments = pd.read_csv(manifest_dir / 'compounds.csv')
    selected = assignments[(assignments.fold == fold) & (assignments.split == split)]
    if selected.empty:
        raise ValueError(f'No assignments for fold={fold}, split={split}.')
    pairs = pd.read_csv(manifest_dir / 'pairs.csv', dtype={'rna_sample_id': str, 'control_rna_sample_id': str,
                                                         'image_id': str, 'control_image_id': str})
    return pairs[pairs.chemical_id.isin(selected.chemical_id)].reset_index(drop=True)


def _read_expression_rows(handle, rows):
    """Read sorted selected rows from dense or CSR H5AD without reading all X."""
    rows = np.asarray(rows, dtype=np.int64)
    x = handle['X']
    if isinstance(x, h5py.Dataset):
        return np.asarray(x[rows], dtype=np.float32)
    encoding = x.attrs.get('encoding-type', '')
    if isinstance(encoding, bytes):
        encoding = encoding.decode()
    if encoding != 'csr_matrix':
        raise ValueError(f'Only dense/CSR H5AD X supported, found {encoding}.')
    output = np.zeros((len(rows), int(x.attrs['shape'][1])), dtype=np.float32)
    for i, row in enumerate(rows):
        start, end = x['indptr'][row:row + 2]
        output[i, x['indices'][start:end]] = x['data'][start:end]
    return output


def normalize_expression(raw, target_sum=1e4):
    raw = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError('Library normalization requires finite nonnegative expression counts.')
    totals = raw.sum(axis=1, keepdims=True, dtype=np.float64)
    scale = np.divide(target_sum, totals, out=np.zeros_like(totals), where=totals > 0)
    return np.log1p(raw * scale).astype(np.float32)


def prepare_arrays(manifest_dir, fold, n_top_genes=2000, target_sum=1e4, chunk_rows=64):
    """Fit training-only HVGs and cache normalized expression for one fold.

    Explicit expensive opt-in. Call in a scheduled job. No test/validation row
    is passed to the HVG estimator. Ordered genes and original X row positions
    are written alongside the mmap array.
    """
    import anndata as ad
    import scanpy as sc

    manifest_dir = Path(manifest_dir)
    config = json.loads((manifest_dir / 'config.json').read_text())
    for name, expected in config['manifest_sha256'].items():
        if hashlib.sha256((manifest_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Manifest changed: {name}; regenerate manifests before arrays.')
    h5ad = Path(config['h5ad']['path'])
    _, genes = read_h5_metadata(h5ad)
    if _hash(json.dumps(genes)) != config['h5ad_gene_order_sha256']:
        raise ValueError('H5AD gene order changed since manifest generation.')
    train = load_split_pairs(manifest_dir, fold, 'train')
    train_rows = np.array(sorted(set(train.rna_row) | set(train.control_rna_row)), dtype=np.int64)
    all_rows = np.sort(pd.read_csv(manifest_dir / 'rna_samples.csv').x_row.unique()).astype(np.int64)
    with h5py.File(h5ad, 'r') as handle:
        train_expr = np.empty((len(train_rows), len(genes)), dtype=np.float32)
        for start in range(0, len(train_rows), chunk_rows):
            rows = train_rows[start:start + chunk_rows]
            train_expr[start:start + len(rows)] = normalize_expression(_read_expression_rows(handle, rows), target_sum)
        training = ad.AnnData(train_expr, var=pd.DataFrame(index=genes))
        sc.pp.highly_variable_genes(training, flavor='seurat', n_top_genes=min(n_top_genes, len(genes)))
        gene_indices = np.flatnonzero(training.var.highly_variable.to_numpy())
        # Resolve any threshold ties deterministically to an exact input width.
        if len(gene_indices) > n_top_genes:
            scores = np.asarray(training.var.dispersions_norm, dtype=float)
            order = np.lexsort((np.arange(len(genes)), -np.nan_to_num(scores, nan=-np.inf)))
            gene_indices = np.sort(order[:n_top_genes])
        if len(gene_indices) != min(n_top_genes, len(genes)):
            raise ValueError(f'HVG fit returned {len(gene_indices)} genes, expected {min(n_top_genes, len(genes))}.')
        del training, train_expr
        output = manifest_dir / 'arrays' / f'fold_{fold}'
        output.mkdir(parents=True, exist_ok=True)
        expression = np.lib.format.open_memmap(output / 'expression.npy', mode='w+', dtype='float32',
                                               shape=(len(all_rows), len(gene_indices)))
        for start in range(0, len(all_rows), chunk_rows):
            rows = all_rows[start:start + chunk_rows]
            expression[start:start + len(rows)] = normalize_expression(_read_expression_rows(handle, rows), target_sum)[:, gene_indices]
        expression.flush()
        del expression
    np.save(output / 'row_positions.npy', all_rows, allow_pickle=False)
    preprocessing = {'schema_version': SCHEMA_VERSION, 'fold': fold,
                     'normalization': {'target_sum': target_sum, 'log1p': True, 'library_size_genes': 'all source genes', 'zscore': False},
                     'hvg_flavor': 'seurat', 'n_genes': len(gene_indices),
                     'ordered_genes': [genes[i] for i in gene_indices], 'gene_indices': gene_indices.tolist(),
                     'fit_x_rows': train_rows.tolist(), 'fit_treatment_sample_ids': sorted(train.rna_sample_id.unique()),
                     'fit_control_sample_ids': sorted(train.control_rna_sample_id.unique()),
                     'manifest_sha256': config['manifest_sha256'], 'h5ad_gene_order_sha256': config['h5ad_gene_order_sha256']}
    (output / 'preprocessing.json').write_text(json.dumps(preprocessing, indent=2) + '\n')
    return preprocessing


class RevisionPairedDataset:
    """Fold-specific paired RNA dataset, optionally loading four-channel TIFFs.

    ``sampling='condition'`` gives ``replicates`` items per condition; ``well``
    gives that many items per treatment well; ``pair`` visits every strict pair.
    Evaluation choices are deterministic. Training may sample within its group
    using worker-seeded Python RNG. Control identities remain fixed/matched.
    By default image paths are returned for cached OpenPhenom feature loading.
    """

    def __init__(self, manifest_dir, fold, split, sampling='condition', replicates=1,
                 load_images=False, image_size=256, seed=42, stochastic_train=True):
        self.manifest_dir, self.fold, self.split = Path(manifest_dir), fold, split
        self.pairs = load_split_pairs(manifest_dir, fold, split)
        self.pairs['target_smiles'] = self.pairs.canonical_smiles
        self.pairs['timepoint'] = self.pairs.time
        self.frame = self.pairs
        self.sampling, self.replicates = sampling, int(replicates)
        self.load_images, self.image_size = load_images, image_size
        self.seed, self.stochastic_train = seed, stochastic_train
        if self.replicates < 1:
            raise ValueError('replicates must be positive.')
        arrays = self.manifest_dir / 'arrays' / f'fold_{fold}'
        self.preprocessing = json.loads((arrays / 'preprocessing.json').read_text())
        current = json.loads((self.manifest_dir / 'config.json').read_text())
        if self.preprocessing['manifest_sha256'] != current['manifest_sha256']:
            raise ValueError('Cached expression belongs to a different manifest.')
        self.expression = np.load(arrays / 'expression.npy', mmap_mode='r')
        self.row_lookup = {int(row): i for i, row in enumerate(np.load(arrays / 'row_positions.npy'))}
        self.n_genes = self.expression.shape[1]
        image_table = pd.read_csv(self.manifest_dir / 'images.csv', dtype={'image_id': str})
        self.image_paths = image_table.set_index('image_id').file_path.to_dict()
        if sampling == 'pair':
            self.groups = [[i] for i in range(len(self.pairs))]
        elif sampling in {'condition', 'well'}:
            key = 'condition_id' if sampling == 'condition' else 'image_well_id'
            self.groups = [list(indices) for _, indices in sorted(self.pairs.groupby(key).groups.items())]
        else:
            raise ValueError('sampling must be condition, well, or pair.')
        repeats = self.replicates if sampling != 'pair' else 1
        self.drug_labels = np.repeat([int(self.pairs.iloc[group[0]].drug_label)
                                      for group in self.groups], repeats)

    def __len__(self):
        return len(self.groups) * (self.replicates if self.sampling != 'pair' else 1)

    def _image(self, path):
        import tifffile
        import torch
        channels = [np.asarray(tifffile.imread(filename), dtype=np.float32).squeeze()
                    for filename in path.split('|')]
        if len(channels) != 4 or any(channel.ndim != 2 for channel in channels):
            raise ValueError(f'Expected four 2-D GDP channels: {path}')
        image = np.stack(channels)
        for i, channel in enumerate(image):
            low, high = channel.min(), channel.max()
            image[i] = (channel - low) / (high - low) if high > low else np.zeros_like(channel)
        tensor = torch.from_numpy(image)
        if tuple(tensor.shape[-2:]) != (self.image_size, self.image_size):
            tensor = torch.nn.functional.interpolate(tensor[None], size=(self.image_size, self.image_size),
                                                     mode='bilinear', align_corners=False)[0]
        return tensor

    def __getitem__(self, index):
        import torch
        replicates = self.replicates if self.sampling != 'pair' else 1
        group_index, replicate = divmod(index, replicates)
        group = self.groups[group_index]
        if self.split == 'train' and self.stochastic_train and self.sampling != 'pair':
            pair_index = random.choice(group)
        else:
            # Distinct positions until the group is exhausted, independent of access order.
            start = int(_hash(f'{self.seed}|{self.fold}|{self.split}|{group_index}'), 16) % len(group)
            pair_index = group[(start + replicate) % len(group)]
        row = self.pairs.iloc[pair_index]
        control_path = self.image_paths[row.control_image_id]
        treatment_path = self.image_paths[row.image_id]
        output = {
            'control_rna': torch.from_numpy(np.array(self.expression[self.row_lookup[int(row.control_rna_row)]], copy=True)),
            'treatment_rna': torch.from_numpy(np.array(self.expression[self.row_lookup[int(row.rna_row)]], copy=True)),
            'control_image_path': control_path, 'treatment_image_path': treatment_path,
            'drug_label': torch.tensor(int(row.drug_label), dtype=torch.long),
            'condition_label': torch.tensor(int(row.condition_label), dtype=torch.long),
            'target_smiles': row.canonical_smiles, 'compound': row.compound,
            'condition_id': row.condition_id, 'pair_id': row.pair_id,
            'cell_line': row.cell_line, 'dose': float(row.dose), 'time': float(row.time),
            'timepoint': float(row.time),
            'sample_id': row.rna_sample_id, 'control_sample_id': row.control_rna_sample_id,
            'image_id': row.image_id, 'control_image_id': row.control_image_id,
        }
        if self.load_images:
            output['ctrl_image'] = self._image(control_path)
            output['image'] = self._image(treatment_path)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    manifest = commands.add_parser('manifest', help='Metadata-only strict pair/fold manifest generation.')
    manifest.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/gdp/manifests')
    manifest.add_argument('--rna-metadata', type=Path, default=DEFAULT_GDP / 'processed_data/GDPx1x2_metadata.csv')
    manifest.add_argument('--image-metadata', type=Path, default=DEFAULT_GDP / 'GDPx3/metadata_updated.csv')
    manifest.add_argument('--h5ad', type=Path, default=DEFAULT_GDP / 'processed_data/GDPx1x2.h5ad')
    manifest.add_argument('--image-manifest', type=Path, default=DEFAULT_GDP / 'processed_data/image_manifest.csv')
    manifest.add_argument('--drug-table', type=Path, default=DEFAULT_DRUGS)
    manifest.add_argument('--n-folds', type=int, default=5)
    manifest.add_argument('--seed', type=int, default=42)
    manifest.add_argument('--val-groups', type=int, default=4)
    manifest.add_argument('--expected-compounds', type=int, default=39)
    arrays = commands.add_parser('prepare-arrays', help='Explicit expression preparation; run in a compute job.')
    arrays.add_argument('--manifest-dir', type=Path, required=True)
    arrays.add_argument('--fold', type=int, required=True)
    arrays.add_argument('--n-top-genes', type=int, default=2000)
    arrays.add_argument('--target-sum', type=float, default=1e4)
    arrays.add_argument('--chunk-rows', type=int, default=64)
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'manifest':
        config = build_manifests(**args)
        print(json.dumps({'coverage': config['coverage'], 'fold_summary': config['fold_summary']}, indent=2))
    else:
        preprocessing = prepare_arrays(**args)
        print(json.dumps({'fold': preprocessing['fold'], 'n_genes': preprocessing['n_genes'],
                          'fit_rows': len(preprocessing['fit_x_rows'])}, indent=2))


if __name__ == '__main__':
    main()
