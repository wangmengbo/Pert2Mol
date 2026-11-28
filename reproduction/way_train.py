"""Train the four compound-disjoint Way RNA and Cell Painting encoders."""
import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import conditional_train as core
from way_chemistry import ChemTargets
from way_encoders import ARMS, encode_batch, make_encoder


class PairedProfiles(Dataset):
    def __init__(self, args, split):
        assert split in ('train', 'val')
        prepared = args.manifest_dir
        pairs = pd.read_csv(prepared / 'pairs.csv', keep_default_na=False,
                            dtype={'pair_id': str, 'condition_id': str})
        assert pairs.condition_id.is_unique and set(pairs.split) == {'train', 'val'}
        train_drugs, val_drugs = [set(pairs.loc[pairs.split.eq(s), 'chemical_id']) for s in ('train', 'val')]
        if json.loads((prepared / 'preparation.json').read_text()).get('compound_heldout'):
            assert train_drugs.isdisjoint(val_drugs)
        else:
            assert val_drugs <= train_drugs
        self.split, self.cache_dir = split, args.cache_dir
        self.frame = pairs.loc[pairs.split.eq(split)].reset_index(drop=True)
        with np.load(prepared / 'arrays.npz', allow_pickle=False) as archive:
            treatment, control = archive['treatment'], archive['control']
        assert treatment.shape == (len(pairs), args.n_genes) and np.isfinite(treatment).all()
        self.treatment = torch.from_numpy(treatment[pairs.split.eq(split).to_numpy()])
        self.control = torch.from_numpy(control)
        self.base = SimpleNamespace(frame=self.frame, pairs=self.frame, n_genes=args.n_genes,
                                    preprocessing={'source': 'paired expression profiles', 'n_genes': args.n_genes})
        self.molecules = torch.load(self.cache_dir / 'molecules.pt', map_location='cpu', weights_only=False)
        self.smiles_index = {value: index for index, value in enumerate(self.molecules['smiles'])}
        assert set(self.frame.canonical_smiles) <= set(self.smiles_index)
        self.patch = torch.zeros(1, 384)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return dict(control_rna=self.control[int(row.control_row)], treatment_rna=self.treatment[index],
            latent=self.molecules['latents'][self.smiles_index[row.canonical_smiles], 0],
            drug_label=int(row.drug_label), condition_label=int(row.condition_label),
            control_patches=self.patch, treatment_patches=self.patch,
            target_smiles=row.canonical_smiles, compound=row.compound, condition_id=row.condition_id,
            cell_line=row.cell_line, dose=float(row.dose), control_row=int(row.control_row))


class WayPairs(PairedProfiles):
    modalities = 'rna+cp'

    def __init__(self, args, split):
        super().__init__(args, split)
        with np.load(args.manifest_dir / 'arrays.npz', allow_pickle=False) as a:
            cp_t, cp_c = a['cp_treatment'], a['cp_control']
        mask = pd.read_csv(args.manifest_dir / 'pairs.csv', usecols=['split']).split.eq(split).to_numpy()
        width = json.loads((args.manifest_dir / 'image_config.json').read_text())['n_features']
        assert width > 0 and cp_t.shape == cp_c.shape == (len(mask), width)
        assert np.isfinite(cp_t).all() and np.isfinite(cp_c).all()
        self.cp_treatment, self.cp_control = torch.from_numpy(cp_t[mask]), torch.from_numpy(cp_c)
        self.patch = torch.zeros(1, width)  # RNA-only arms: constant zero token of the CP width

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if self.modalities == 'rna+cp':
            item['treatment_patches'] = self.cp_treatment[index][None]
            item['control_patches'] = self.cp_control[item['control_row']][None]
        return item


def main():
    parser = core.parser()
    next(action for action in parser._actions if action.dest == "representation").choices = ARMS
    parser.add_argument("--image-dim", type=int, default=384)
    args = parser.parse_args()
    args.modalities = "rna+cp"
    assert args.n_genes == 978 and args.image_dim == 384 and args.workers == 0
    assert args.molecular_alignment and args.molecular_pretrain_weight == args.molecular_flow_weight > 0
    assert 0 < args.pretrain_steps and 0 < args.encoder_freeze_steps < args.flow_steps <= args.schedule_steps
    assert args.manifest_dir == args.cache_dir
    args.adapter_sources = ("reproduction/way_train.py", "reproduction/way_encoders.py", "reproduction/way_chemistry.py")
    core.CachedPairs, core.TrainingFingerprintTargets = WayPairs, ChemTargets
    core.make_encoder, core.encode_batch = make_encoder, encode_batch
    core.encoder_diagnostics = lambda encoder, features: {}
    core.projection_gradient_alignment = lambda encoder, flow, auxiliary: {}
    core.encoder_contract = lambda a: dict(representation=a.representation, generator_condition_shape=[2, 256],
        cp_feature_groups_sha256=hashlib.sha256((a.manifest_dir / "cp_feature_groups.csv").read_bytes()).hexdigest())
    checkpoint = core.checkpoint

    def keep_candidate(path, model, encoder, ema_model, ema_encoder, opt, step, args, best):
        checkpoint(path, model, encoder, ema_model, ema_encoder, opt, step, args, best)
        if path.name == 'last.pt':
            candidate = path.with_name(f'step_{step:08d}.pt')
            if not candidate.exists():
                os.link(path, candidate)

    core.checkpoint = keep_candidate
    try:
        core.train(args)
    except core.CleanPause as pause:
        print(str(pause), flush=True)
        return core.PAUSE_EXIT_CODE
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
