"""Original paired GDP architecture and its three minimal representations."""
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

import conditional_train as core
from fm_encoders import BulkRNAEncoder
from gdp_encoders import RevisionConditionEncoder, RevisionImageAdapter
from gdp_plain_data import CachedPairs, sha


ARMS = ("paired", "treatment", "difference", "concat")


def concat_slots(projection, control, treatment):
    return projection(torch.cat((control, treatment), dim=-1)).chunk(2, dim=-1)


class PlainRNA(nn.Module):
    def __init__(self, arm, n_genes):
        super().__init__()
        self.arm = arm
        self.trunk = BulkRNAEncoder(n_genes=n_genes, num_cross_attn_layers=0)
        if arm == "concat":
            self.concat = nn.Linear(512, 512)

    def pool(self, expression):
        tokens = self.trunk.self_attention(self.trunk._tokenize(expression))
        return self.trunk._pool(tokens)

    def forward(self, control, treatment):
        if self.arm == "concat":
            left, right = concat_slots(self.concat, self.pool(control), self.pool(treatment))
        else:
            left = right = self.pool(treatment - control if self.arm == "difference" else treatment)
        return self.trunk.control_projector(left), self.trunk.treatment_projector(right)


class PlainCP(nn.Module):
    _pool = RevisionImageAdapter._pool

    def __init__(self, arm, width):
        super().__init__()
        self.arm = arm
        self.pooling_attn = nn.Sequential(nn.Linear(width, 1), nn.Tanh())
        self.projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.LayerNorm(128))
        if arm == "concat":
            self.concat = nn.Linear(2 * width, 2 * width)

    def forward(self, control, treatment):
        treatment = self._pool(treatment.to(self.projection[1].weight.dtype))
        if self.arm == "treatment":
            left = right = treatment
        else:
            control = self._pool(control.to(treatment.dtype))
            if self.arm == "difference":
                left = right = treatment - control
            else:
                left, right = concat_slots(self.concat, control, treatment)
        return self.projection(left), self.projection(right)


class PlainCondition(RevisionConditionEncoder):
    """Use the original assembly of two CP/RNA slots for each simple arm."""

    def __init__(self, arm, n_genes, image_dim):
        nn.Module.__init__(self)
        assert arm in ARMS[1:]
        self.representation = arm
        self.condition_dim = 256
        self.image_backbone = None
        self.rna_encoder = PlainRNA(arm, n_genes)
        self.image_encoder = PlainCP(arm, image_dim)


def make_encoder(args):
    if args.representation == "paired":
        return RevisionConditionEncoder("paired", n_genes=args.n_genes, image_dim=args.image_dim)
    return PlainCondition(args.representation, args.n_genes, args.image_dim)


@lru_cache(maxsize=4)
def prior_digest(path):
    return sha(path)


def contract(args):
    return dict(
        protocol="GDP original architecture and plain representation ablation",
        arm=args.representation,
        data_contract_sha256=args.expected_preparation_sha256,
        pretraining="Fit-only SupCon and soft cross-modal alignment",
        generator="ReT SERE, 2 x 256 slots, CP128 followed by RNA128",
        prior_sha256=args.chemical_prior_sha256,
        prior_scope="Unconditional chemistry-only R4 flow, no phenotype encoder",
        cp_difference="Independently attention-pool cached OpenPhenom patches before subtraction",
        rna_difference="Treatment minus control in the common fit-standardized RNA space",
        closed_original_architecture=True,
        wrapper_sha256=sha(__file__),
    )


def parser():
    parser = core.parser()
    next(action for action in parser._actions if action.dest == "representation").choices = ARMS
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--expected-preparation-sha256", required=True)
    parser.add_argument("--nuisance-stats", type=Path, required=True)
    parser.add_argument("--nuisance-stats-sha256", required=True)
    parser.add_argument("--chemical-prior", type=Path, required=True)
    parser.add_argument("--chemical-prior-sha256", required=True)
    parser.add_argument("--image-dim", type=int, default=384)
    return parser


def main():
    args = parser().parse_args()
    args.adapter_sources = ("reproduction/gdp_plain_train.py", "reproduction/gdp_plain_data.py", "reproduction/gdp_encoders.py")
    assert args.device == "cuda" and args.workers == 0 and not args.resident_cache
    assert args.pretrain_steps > 0 and 0 < args.flow_steps <= args.schedule_steps
    assert not args.molecular_alignment and args.molecular_flow_weight == args.molecular_pretrain_weight == 0
    assert not args.encoder_freeze_steps and not args.generator_freeze_steps
    assert args.selection_weights == "raw"
    assert prior_digest(args.chemical_prior) == args.chemical_prior_sha256

    stock_flow = core.make_flow

    def initialized_flow(current):
        flow = stock_flow(current)
        flow.load_state_dict(
            torch.load(args.chemical_prior, map_location="cpu", mmap=True, weights_only=True), strict=True
        )
        return flow

    core.make_flow, core.make_encoder = initialized_flow, make_encoder
    core.CachedPairs, core.encoder_contract = CachedPairs, contract
    try:
        core.train(args)
    except core.CleanPause as error:
        print(error, flush=True)
        return core.PAUSE_EXIT_CODE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
