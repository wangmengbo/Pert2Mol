"""Decode a frozen Way selection or compound-disjoint evaluation roster."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

import numpy as np
import pandas as pd
from rdkit import Chem
import torch
from torch.utils.data import default_collate

from gdp_generate import MoleculeScorer, decode_latents, integrate_flow
from gdp_train import amp, load_ae, make_flow
from way_encoders import ARMS, encode_batch, make_encoder

DRAWS = 16
BATCH = 50
PERMUTED = 'whole_target_permutation'


def parent_key(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f'Invalid target SMILES {smiles!r}')
    return Chem.MolToInchiKey(molecule)[:14]


def profiles(prepared, manifest):
    pairs = pd.read_csv(prepared / 'pairs.csv', keep_default_na=False)
    assert pairs.condition_id.is_unique
    indices = pairs.reset_index().set_index('condition_id').loc[manifest.condition_id, 'index'].to_numpy()
    ordered = pairs.iloc[indices]
    assert ordered.split.eq('val').all()
    assert ordered.canonical_smiles.tolist() == manifest.compound.tolist()
    assert ordered.control_row.tolist() == manifest.control_row.astype(int).tolist()
    assert ordered.dose.tolist() == manifest.dose.astype(float).tolist()
    assert ordered.cell_line.tolist() == manifest.cell_line.tolist()
    control = ordered.control_row.to_numpy()
    with np.load(prepared / 'arrays.npz', allow_pickle=False) as arrays:
        assert len(arrays['treatment']) == len(arrays['cp_treatment']) == len(pairs)
        tensors = [arrays['control'][control], arrays['treatment'][indices],
                   arrays['cp_control'][control, None, :], arrays['cp_treatment'][indices, None, :]]
    width = json.loads((prepared / 'image_config.json').read_text())['n_features']
    assert [tensor.shape[1:] for tensor in tensors] == [(978,), (978,), (1, width), (1, width)]
    assert all(np.isfinite(tensor).all() for tensor in tensors)
    keys = ('control_rna', 'treatment_rna', 'control_patches', 'treatment_patches')
    return {cid: {key: torch.from_numpy(tensor[i]) for key, tensor in zip(keys, tensors, strict=True)}
            for i, cid in enumerate(manifest.condition_id)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--fitting-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--ae-checkpoint', type=Path, required=True)
    parser.add_argument('--donors', type=Path, required=True, help='Frozen JSON map from target to donor condition ID')
    parser.add_argument('--panel', choices=('selection', 'compound_disjoint'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    manifest = pd.read_csv(args.prepared / 'eval_manifest.csv', keep_default_na=False)
    expected = 106 if args.panel == 'selection' else 191
    assert len(manifest) == expected and manifest.condition_id.is_unique
    lookup = manifest.set_index('condition_id', verify_integrity=True)
    target_parents = {cid: parent_key(smiles) for cid, smiles in lookup.compound.items()}
    assert len(set(target_parents.values())) == expected
    donors = json.loads(args.donors.read_text())
    assert set(donors) == set(donors.values()) == set(lookup.index)
    assert all(target_parents[cid] != target_parents[donor] for cid, donor in donors.items())
    fit = pd.read_csv(args.fitting_dir / 'pairs.csv', keep_default_na=False).query("split == 'train'").canonical_smiles.unique()
    fit_parents = {parent_key(smiles) for smiles in fit}
    assert len(fit_parents) == 713 and not (fit_parents & set(target_parents.values()))
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    train = SimpleNamespace(**saved['args'])
    assert saved['phase'] == 'flow' and train.seed in (1, 2, 3) and train.representation in ARMS
    train.manifest_dir = train.cache_dir = args.fitting_dir
    device = torch.device(args.device)
    flow = make_flow(train).to(device).eval()
    encoder = make_encoder(train).to(device).eval()
    flow.load_state_dict(saved['model'], strict=True)
    encoder.load_state_dict(saved['encoder'], strict=True)
    ae = load_ae(args.ae_checkpoint, device)
    scorer = MoleculeScorer(fit)
    features = profiles(args.prepared, manifest)
    with args.output.open('x', newline='') as stream, torch.inference_mode():
        writer = None
        for draw in range(DRAWS):
            for start in range(0, expected, BATCH):
                cids = manifest.condition_id.iloc[start:start+BATCH].tolist()
                seeds = [zlib.crc32(f'{cid}|{draw}'.encode()) for cid in cids]
                for mode in ('correct', PERMUTED):
                    donor_batch = [cid if mode == 'correct' else donors[cid] for cid in cids]
                    batch = default_collate([features[cid] for cid in donor_batch])
                    noise = torch.stack([torch.randn(64, 127, 1, generator=torch.Generator().manual_seed(seed))
                                         for seed in seeds]).to(device)
                    with amp(device):
                        encoded = encode_batch(encoder, batch, device)
                    latent = integrate_flow(flow, noise, encoded['y'], encoded['pad_mask'], 50, 1., 1.)
                    molecules = decode_latents(latent, ae, batch_size=25)
                    for smiles, cid, donor, seed in zip(molecules, cids, donor_batch, seeds, strict=True):
                        target = lookup.at[cid, 'compound']
                        row = dict(condition_id=cid, compound=target_parents[cid], target_smiles=target,
                                   conditioning_mode=mode, draw=draw, training_seed=train.seed,
                                   representation=train.representation, donor_condition_id=donor, noise_seed=seed,
                                   **scorer.score(smiles, target, lookup.at[donor, 'compound']))
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)


if __name__ == '__main__':
    main()
