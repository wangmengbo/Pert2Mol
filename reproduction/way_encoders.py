"""Treatment, difference, concat and Simple C+D on Way RNA and CP."""
from contextlib import contextmanager
from types import MethodType

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from gdp_encoders import RevisionConditionEncoder, RevisionImageAdapter
from way_chemistry import ChemHeads

ARMS = ("treatment", "difference_input", "concat", "control_delta_simple")
D = 384


class CPTokenizer(nn.Module):
    def __init__(self, group_id, d=D, seed=16001):
        super().__init__()
        group_id = np.asarray(group_id)
        sizes = np.bincount(group_id)
        g, n = len(sizes), int(sizes.max())
        index, mask = np.zeros((g, n), np.int64), np.zeros((g, n), np.float32)
        for i in range(g):
            members = np.flatnonzero(group_id == i)
            index[i, :len(members)], mask[i, :len(members)] = members, 1
        self.n_features, self.n_groups = len(group_id), g
        self.register_buffer('index', torch.from_numpy(index))
        self.register_buffer('mask', torch.from_numpy(mask))
        generator = torch.Generator().manual_seed(seed)
        weight = torch.randn(g, n, d, generator=generator) / torch.from_numpy(np.sqrt(sizes))[:, None, None].float()
        self.weight = nn.Parameter(weight * self.mask[..., None])
        self.bias = nn.Parameter(torch.zeros(g, d))
        self.group_embedding = nn.Parameter(torch.randn(g, d, generator=generator) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):  # [B,1,F] or [B,F] -> [B,G,d]
        x = x.reshape(x.shape[0], -1)
        assert x.shape[1] == self.n_features, x.shape
        grouped = x[:, self.index] * self.mask  # [B,G,N]
        return self.norm(torch.einsum('bgn,gnd->bgd', grouped, self.weight) + self.bias + self.group_embedding)


@contextmanager
def fixed_seed(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


class TokenizedImageAdapter(nn.Module):
    """mode in treatment | difference_input | concat | original_paired; `inner` is the unchanged RevisionImageAdapter of the matching pooled/cross design."""
    def __init__(self, mode, tokenizer, inner):
        super().__init__()
        self.mode, self.tokenizer, self.inner, self.dim = mode, tokenizer, inner, inner.dim

    def forward(self, control, treatment):
        if self.mode == 'treatment':
            return self.inner(None, self.tokenizer(treatment))
        if self.mode == 'difference_input':
            return self.inner(None, self.tokenizer(treatment - control))
        return self.inner(self.tokenizer(control), self.tokenizer(treatment))


class ControlFusion(nn.Module):
    """The Delta token path stays intact. Only C provides the correction."""

    def __init__(self, width, learned):
        super().__init__()
        self.learned = learned
        self.control = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        self.output = nn.Linear(64, width)
        nn.init.normal_(self.output.weight, std=0.001)
        nn.init.zeros_(self.output.bias)
        if learned:
            self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
            self.attention = nn.MultiheadAttention(64, 4, batch_first=True)

    def forward(self, delta, control):
        keys = self.control(control)
        if self.learned:
            update, _ = self.attention(self.query(delta), keys, keys, need_weights=False)
        else:
            update = keys.mean(1, keepdim=True)
        return delta + self.output(update)


def rna_forward(self, control, treatment):
    trunk = self.trunk
    delta = trunk.self_attention(trunk._tokenize(treatment - control))
    baseline = trunk.self_attention(trunk._tokenize(control))
    pooled = trunk._pool(self.control_fusion(delta, baseline))
    left, right = self.fusion(pooled, pooled)
    return trunk.control_projector(left), trunk.treatment_projector(right)


def cp_forward(self, control, treatment):
    delta = self.tokenizer(treatment - control)
    baseline = self.tokenizer(control)
    return self.inner(None, self.control_fusion(delta, baseline))


def encode_batch(encoder, batch, device):
    keys = ["control_rna", "treatment_rna", "control_patches", "treatment_patches"]
    if encoder.uses_dose_metadata:
        keys.append("dose")
    return encoder(*(batch[key].to(device, non_blocking=True) for key in keys))


def attach(encoder, pairs):
    heads = ChemHeads(pairs, in_dim=512)  # rna_embedding (256) ++ image_embedding (256)
    encoder.molecular_heads = heads
    base = encoder.__class__

    class Aligned(base):
        def forward(self, *inputs):
            features = super().forward(*inputs)
            phenotype = torch.cat([features['rna_embedding'], features['image_embedding']], dim=-1).float()
            features['molecular_logits'] = (F.normalize(self.molecular_heads.rna_head(phenotype), dim=-1),
                                            F.normalize(self.molecular_heads.mol_tower(self.molecular_heads.fp), dim=-1), None,
                                            self.molecular_heads.row, self.molecular_heads.soft)
            return features

    encoder.__class__ = Aligned


def make_encoder(args):
    assert args.representation in ARMS and args.n_genes == 978 and args.image_dim == D
    simple = args.representation == "control_delta_simple"
    mode = "difference_input" if simple else args.representation
    mapped = "difference" if mode == "difference_input" else mode
    encoder = RevisionConditionEncoder(representation=mapped, n_genes=args.n_genes, image_dim=D)
    encoder.representation = mode
    cfg = encoder.config
    groups = pd.read_csv(args.manifest_dir / "cp_feature_groups.csv")
    with fixed_seed(16002):
        tokenizer = CPTokenizer(groups.group_id.to_numpy())
        inner_rep = "concat" if mode == "concat" else "treatment"
        inner = RevisionImageAdapter(inner_rep, D, cfg['image_cross_layers'], cfg['image_heads'], cfg['dropout'])
        encoder.image_encoder = TokenizedImageAdapter(mode, tokenizer, inner)
    if simple:
        encoder.rna_encoder.control_fusion = ControlFusion(encoder.rna_encoder.trunk.d_model, False)
        encoder.image_encoder.control_fusion = ControlFusion(encoder.image_encoder.dim, False)
        encoder.rna_encoder.forward = MethodType(rna_forward, encoder.rna_encoder)
        encoder.image_encoder.forward = MethodType(cp_forward, encoder.image_encoder)
    pairs = pd.read_csv(args.manifest_dir / "pairs.csv", keep_default_na=False)
    attach(encoder, pairs[pairs.split.eq("train")])
    encoder.uses_dose_metadata = False
    return encoder
