"""Molecular alignment for Way fit compounds."""

import hashlib
import json

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from torch import nn
from torch.nn import functional as F

TEMPERATURE, ALPHA = 0.1, 0.5


def fingerprints(smiles):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    table, bits = [], []
    for s in smiles:
        fp = generator.GetFingerprint(Chem.MolFromSmiles(s))
        array = np.zeros(1024, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, array)
        table.append(array)
        bits.append(fp)
    tanimoto = np.stack([DataStructs.BulkTanimotoSimilarity(fp, bits) for fp in bits]).astype(np.float32)
    return np.stack(table), tanimoto


class ChemHeads(nn.Module):
    def __init__(self, pairs, in_dim=256, dim=128):
        super().__init__()
        assert pairs.split.eq('train').all(), 'chemistry heads may only use train rows'
        mapping = pairs[['drug_label', 'canonical_smiles']].drop_duplicates().sort_values('drug_label')
        assert not mapping.drug_label.duplicated().any()
        unique = sorted(mapping.canonical_smiles.unique())  # drugs that share a structure (salt/solvate/enantiomer duplicates) share one molecule row
        table, tanimoto = fingerprints(unique)
        soft = torch.softmax(torch.from_numpy(tanimoto) / TEMPERATURE, dim=1)
        row = torch.full((int(pairs.drug_label.max()) + 1,), -1, dtype=torch.long)
        row[torch.from_numpy(mapping.drug_label.to_numpy())] = torch.tensor([unique.index(s) for s in mapping.canonical_smiles])
        self.register_buffer('fp', torch.from_numpy(table))
        self.register_buffer('soft', soft)
        self.register_buffer('row', row)
        self.rna_head = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 512), nn.GELU(), nn.Linear(512, dim))
        self.mol_tower = nn.Sequential(nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, dim))
        self.metadata = dict(source_split='train', compounds=len(unique), fingerprint='Morgan r2 1024', alpha=ALPHA, temperature=TEMPERATURE,
            mapping_sha256=hashlib.sha256(json.dumps(mapping.to_dict(orient='records'), sort_keys=True).encode()).hexdigest(),
            validation_or_test_labels_used=False)


def attach(encoder, pairs):
    """Patch one encoder instance (EMA copies made later by deepcopy inherit the patch)."""
    heads = ChemHeads(pairs)
    encoder.molecular_heads = heads
    base_class = encoder.__class__

    class Chem(base_class):
        def forward(self, control, treatment, control_patches, treatment_patches, control_alt=None):
            features = super().forward(control, treatment, control_patches, treatment_patches)
            vec = lambda f: F.normalize(self.molecular_heads.rna_head(f['rna_embedding'].float()), dim=-1)
            pair = None
            if control_alt is not None:
                pair = (F.normalize(features['rna_embedding'].float(), dim=-1),
                        F.normalize(super().forward(control_alt, treatment, control_patches, treatment_patches)['rna_embedding'].float(), dim=-1))
            features['molecular_logits'] = (vec(features), F.normalize(self.molecular_heads.mol_tower(self.molecular_heads.fp), dim=-1), pair,
                                           self.molecular_heads.row, self.molecular_heads.soft)
            return features

    encoder.__class__ = Chem
    return heads


class ChemTargets:
    """Drop-in for the core's TrainingFingerprintTargets (same constructor call, same .loss / .metadata hooks)."""
    ctrl_ratio = 0.0
    metadata = {'objective': 'R4 chemistry alignment (multi-positive, Tanimoto-smoothed) + control consistency', 'validation_or_test_labels_used': False}

    def __init__(self, frame, device):
        assert frame.split.eq('train').all()

    def loss(self, logits, labels):
        rna, mol, pair, row, soft = logits
        rows = row[labels.long()]
        assert (rows >= 0).all(), 'batch contains a molecule outside the train table'
        target = (1 - ALPHA) * F.one_hot(rows, mol.shape[0]).float() + ALPHA * soft[rows]
        chem = -(target * F.log_softmax(rna @ mol.T / TEMPERATURE, dim=-1)).sum(-1).mean()
        if pair is not None:
            chem = chem + self.ctrl_ratio * (1 - F.cosine_similarity(pair[0], pair[1], dim=-1)).mean()
        return chem
