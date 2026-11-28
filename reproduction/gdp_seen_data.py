"""Explicit well/context split adapter for additional seen-compound revision runs.

Never reads the compound-held-out split assignments for sample membership.
Uses only stable old normalization helpers; no old sources/results are modified.
"""
from __future__ import annotations
import hashlib, json, random
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from gdp_data import (_hash, _read_expression_rows, normalize_expression,
    read_h5_metadata, SCHEMA_VERSION)


def load_split_pairs(manifest_dir, fold, split):
    if fold != 0 or split not in {'train','val','test'}:
        raise ValueError('Seen split uses fold 0 and train/val/test only')
    frame=pd.read_csv(Path(manifest_dir)/'pairs.csv', dtype={
        'rna_sample_id':str,'control_rna_sample_id':str,'image_id':str,
        'control_image_id':str})
    selected=frame[frame.split.eq(split)].reset_index(drop=True)
    if selected.empty:
        raise ValueError('Empty explicit sample split: '+split)
    return selected


def assert_split_contract(frame, scope):
    if set(frame.split) != {'train','val','test'} or frame.pair_id.duplicated().any():
        raise ValueError('Invalid split membership or duplicate pair IDs')
    columns=['rna_sample_id','rna_well_id','image_id','image_well_id',
        'control_rna_sample_id','control_rna_well_id','control_image_id','control_image_well_id']
    by={key:frame[frame.split.eq(key)] for key in ('train','val','test')}
    for i,left in enumerate(by):
        for right in list(by)[i+1:]:
            for column in columns:
                if set(by[left][column]) & set(by[right][column]):
                    raise ValueError(f'Cross-split {column}: {left}/{right}')
            if scope=='condition' and set(by[left].condition_id)&set(by[right].condition_id):
                raise ValueError('Cross-split condition ID')
    drugs=set(frame.chemical_id)
    if any(set(part.chemical_id)!=drugs for part in by.values()):
        raise ValueError('Each split must contain every seen compound')
    if scope=='well':
        conditions=set(frame.condition_id)
        if any(set(part.condition_id)!=conditions for part in by.values()):
            raise ValueError('Primary must contain every context in all splits')
    return {key:{'pairs':len(part),'conditions':int(part.condition_id.nunique()),
        'compounds':int(part.chemical_id.nunique()),'rna_wells':int(part.rna_well_id.nunique()),
        'image_wells':int(part.image_well_id.nunique())} for key,part in by.items()}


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


class SeenPairedDataset:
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



if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest-dir', type=Path, required=True)
    cli.add_argument('--fold', type=int, default=0)
    args = cli.parse_args()
    prepare_arrays(args.manifest_dir, args.fold)
