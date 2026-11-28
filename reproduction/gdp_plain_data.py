"""Fit-standardized GDP RNA and cached OpenPhenom arrays for the plain ablation."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def check_prepared(args):
    prepared = Path(args.prepared_dir).resolve()
    marker_path = prepared / 'preparation_complete.json'
    assert sha(prepared / 'data_contract.json') == args.expected_preparation_sha256, 'Preparation contract changed'
    marker, contract = read_json(marker_path), read_json(prepared / 'data_contract.json')
    assert marker['status'] == contract['status'] == 'complete'
    for item in (marker, contract):
        assert item['outer_test_scored'] is False and item['independent_confirmation'] is False
    assert contract['h5_or_raw_images_opened'] is False
    assert marker['data_contract_sha256'] == sha(prepared / 'data_contract.json')
    assert contract['rna_width'] == args.n_genes
    assert contract['cp_patch_shape'][1] == args.image_dim
    for name, expected in contract['files_sha256'].items():
        path = Path(name)
        assert path.is_absolute() and sha(path) == expected, f'Prepared source changed: {name}'
    manifest = Path(args.manifest_dir)
    for name in ('pairs.csv', 'compounds.csv'):
        assert (manifest / name).resolve() == (prepared / name).resolve()
    for name in ('expression.npy', 'row_positions.npy', 'preprocessing.json'):
        assert (manifest / 'arrays' / f'fold_{args.fold}' / name).resolve() == (prepared / name).resolve()
    for path in (Path(args.cache_dir) / 'molecules.pt', Path(args.cache_dir) / 'image_config.json'):
        assert contract['files_sha256'][str(path.absolute())] == sha(path)
    assert Path(args.nuisance_stats).resolve() == (prepared / 'nuisance.pt').resolve()
    assert sha(args.nuisance_stats) == args.nuisance_stats_sha256
    return prepared, contract


class CachedPairs(Dataset):
    def __init__(self, args, split):
        assert split in ('train', 'val')
        prepared, contract = check_prepared(args)
        self.split, self.cache_dir = split, Path(args.cache_dir)
        pairs = pd.read_csv(prepared / 'pairs.csv', keep_default_na=False,
            dtype={name: str for name in ('pair_id', 'condition_id', 'rna_sample_id',
                'control_rna_sample_id', 'image_id', 'control_image_id')})
        assert set(pairs.split) == {'train', 'val'} and pairs.pair_id.is_unique
        train, val = [pairs.loc[pairs.split.eq(role)] for role in ('train', 'val')]
        assert set(val.chemical_id) <= set(train.chemical_id)
        for name in ('condition_id', 'rna_well_id', 'image_well_id',
                     'control_rna_well_id', 'control_image_well_id'):
            assert set(train[name]).isdisjoint(val[name]), f'Cross-role {name}'
        assert pairs.groupby('chemical_id').drug_label.nunique().eq(1).all()
        assert pairs.groupby('drug_label').chemical_id.nunique().eq(1).all()
        self.frame = pairs.loc[pairs.split.eq(split)].reset_index(drop=True)
        assert len(self.frame) == contract['coverage'][split]['pairs'] > 0
        preprocessing = read_json(prepared / 'preprocessing.json')
        assert preprocessing['fold'] == args.fold and preprocessing['n_genes'] == args.n_genes
        self.base = SimpleNamespace(frame=self.frame, pairs=self.frame, n_genes=args.n_genes,
                                    preprocessing=preprocessing)
        positions = np.load(prepared / 'row_positions.npy', allow_pickle=False)
        assert positions.ndim == 1 and len(positions) == len(set(positions.tolist()))
        self.row_lookup = {int(value): index for index, value in enumerate(positions)}
        expression = np.load(prepared / 'expression.npy', mmap_mode='r', allow_pickle=False)
        assert expression.shape == (len(positions), args.n_genes) and np.isfinite(expression).all()
        with np.load(prepared / 'normalization.npz', allow_pickle=False) as archive:
            assert set(archive.files) == {'rna_mean', 'rna_scale', 'cp_mean', 'cp_scale'}
            self.normalization = {key: archive[key].copy() for key in archive.files}
        for modality, dim in (('rna', args.n_genes), ('cp', args.image_dim)):
            mean, scale = [self.normalization[f'{modality}_{key}'] for key in ('mean', 'scale')]
            assert mean.shape == scale.shape == (dim,)
            assert np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()
        self.expression = torch.from_numpy(np.array(
            (expression - self.normalization['rna_mean']) / self.normalization['rna_scale'],
            dtype=np.float32, copy=True))
        assert set(self.frame.rna_row.astype(int)) | set(self.frame.control_rna_row.astype(int)) <= set(self.row_lookup)
        self.patch_shape = tuple(contract['cp_patch_shape'])
        self._normal_patches = {}
        for name in ('control', 'treatment'):
            for path, expected in self.frame[[f'{name}_feature_path', f'{name}_feature_sha256']].drop_duplicates().itertuples(index=False, name=None):
                assert contract['files_sha256'][str(Path(path).absolute())] == expected
        self.molecules = torch.load(self.cache_dir / 'molecules.pt', map_location='cpu', weights_only=False)
        self.smiles_index = {value: index for index, value in enumerate(self.molecules['smiles'])}
        assert len(self.smiles_index) == len(self.molecules['smiles'])
        assert set(self.frame.canonical_smiles) <= set(self.smiles_index)
        expected_shape = (len(self.smiles_index), self.molecules['augmentations'], 64, 127, 1)
        assert tuple(self.molecules['latents'].shape) == expected_shape
        assert torch.isfinite(self.molecules['latents']).all()

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        result = dict(control_rna=self.expression[self.row_lookup[int(row.control_rna_row)]],
            treatment_rna=self.expression[self.row_lookup[int(row.rna_row)]],
            latent=self.molecules['latents'][self.smiles_index[row.canonical_smiles], 0],
            drug_label=int(row.drug_label), condition_label=int(row.condition_label),
            target_smiles=row.canonical_smiles, compound=row.compound,
            condition_id=row.condition_id, pair_id=row.pair_id, cell_line=row.cell_line,
            dose=float(row.dose), time=float(row.time), timepoint=float(row.time),
            sample_id=row.rna_sample_id, control_sample_id=row.control_rna_sample_id,
            image_id=row.image_id, control_image_id=row.control_image_id,
            rna_well_id=row.rna_well_id, image_well_id=row.image_well_id,
            control_rna_well_id=row.control_rna_well_id,
            control_image_well_id=row.control_image_well_id)
        for state in ('control', 'treatment'):
            path = row[f'{state}_feature_path']
            if path not in self._normal_patches:
                patches = np.load(path, mmap_mode='r', allow_pickle=False)
                assert patches.shape == self.patch_shape and np.isfinite(patches).all()
                self._normal_patches[path] = torch.from_numpy(np.array(
                    (patches.astype(np.float32) - self.normalization['cp_mean']) /
                    self.normalization['cp_scale'], dtype=np.float32, copy=True))
            result[f'{state}_patches'] = self._normal_patches[path]
            # Legacy decoder metadata: this names the frozen numeric cache.
            result[f'{state}_image_path'] = path
            result[f'{state}_feature_path'] = path
        return result
