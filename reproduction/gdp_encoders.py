"""Matched representation ablations for the round-one revision.

All variants emit two conditioning slots of 256 channels: image 128 followed by
RNA 128. The slots of ``paired`` retain the original control/treatment meaning;
the other variants use two learned projections of their permitted information.

RNA preprocessing is external and must be fitted using training compounds only.
The default ``difference`` is T-C *after log1p normalization and HVG selection*,
before the shared RNA tokenizer. It is not a subtraction of raw counts. The
optional ``rna_difference_space='feature'`` subtracts independently encoded and
attention-pooled RNA features instead; it is a separate experimental setting.

Images are frozen OpenPhenom patch embeddings, with CLS already removed. Image
``difference`` subtracts independently attention-pooled treatment/control patch
features. It never subtracts pixels or assumes patchwise spatial registration.
Adapters remain trainable; only the optional injected image backbone is frozen.

The RNA tokenizer and self-attention are identical across variants. Paired uses
the existing BulkRNAEncoder and the OpenPhenom bidirectional adapter design.
Alternatives replace token cross-attention with active pooled residual MLPs;
their parameter counts are reported honestly, without unused padding parameters.
No weights are downloaded or loaded by constructing these modules.
"""

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from fm_encoders import BulkRNAEncoder, GeneConditionCrossAttention


REPRESENTATIONS = ("paired", "treatment", "difference", "concat")


class PooledPairMLP(nn.Module):
    """Two residual MLP branches acting on concatenated pooled features.

    Every parameter participates in the forward pass. For treatment/difference
    the two initial inputs are copies of the same allowed representation, so
    these branches cannot recover an excluded control or treatment state.
    """

    def __init__(self, dim: int, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "left": nn.Sequential(nn.Linear(2 * dim, hidden_dim), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden_dim, dim),
                                      nn.Dropout(dropout)),
                "right": nn.Sequential(nn.Linear(2 * dim, hidden_dim), nn.GELU(),
                                       nn.Dropout(dropout), nn.Linear(hidden_dim, dim),
                                       nn.Dropout(dropout)),
                "norm_left": nn.LayerNorm(dim),
                "norm_right": nn.LayerNorm(dim),
            }) for _ in range(layers)
        ])

    def forward(self, left: torch.Tensor, right: torch.Tensor):
        for layer in self.layers:
            joined = torch.cat([left, right], dim=-1)
            left, right = (layer["norm_left"](left + layer["left"](joined)),
                           layer["norm_right"](right + layer["right"](joined)))
        return left, right


class RevisionRNAEncoder(nn.Module):
    """The same RNA trunk with the requested state-combination operation."""

    def __init__(self, representation: str, n_genes: int, n_tokens: int,
                 dim: int, self_layers: int, cross_layers: int, heads: int,
                 dropout: float, difference_space: str):
        super().__init__()
        self.representation = representation
        self.n_genes = n_genes
        self.difference_space = difference_space
        self.trunk = BulkRNAEncoder(
            n_genes=n_genes, n_tokens=n_tokens, d_model=dim,
            n_self_attn_layers=self_layers,
            num_cross_attn_layers=cross_layers if representation == "paired" else 0,
            num_heads=heads, dropout=dropout, output_dim=256,
        )
        if representation != "paired":
            # 2*d -> 4*d -> d roughly matches attention+FFN parameters per branch.
            self.fusion = PooledPairMLP(dim, 4 * dim, cross_layers, dropout)

    def _encode(self, expression):
        return self.trunk._pool(self.trunk.self_attention(self.trunk._tokenize(expression)))

    def forward(self, control: Optional[torch.Tensor], treatment: torch.Tensor):
        if treatment.ndim != 2 or treatment.shape[1] != self.n_genes:
            raise ValueError(f"RNA treatment must have shape [B,{self.n_genes}]")
        if self.representation != "treatment":
            if control is None or control.shape != treatment.shape:
                raise ValueError("RNA control and treatment must have the same shape")
        if self.representation == "paired":
            return self.trunk(control, treatment, return_separate=True)
        if self.representation == "treatment":
            left = right = self._encode(treatment)
        elif self.representation == "difference" and self.difference_space == "input":
            left = right = self._encode(treatment - control)
        else:
            left, right = self._encode(control), self._encode(treatment)
            if self.representation == "difference":
                left = right = right - left
        left, right = self.fusion(left, right)
        return self.trunk.control_projector(left), self.trunk.treatment_projector(right)


class RevisionImageAdapter(nn.Module):
    """Trainable adapter accepting cached frozen [B, patches, channels] tokens."""

    def __init__(self, representation: str, dim: int, cross_layers: int,
                 heads: int, dropout: float):
        super().__init__()
        self.representation = representation
        self.dim = dim
        self.pooling_attn = nn.Sequential(nn.Linear(dim, 1), nn.Tanh())
        self.projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128),
                                        nn.LayerNorm(128))
        if representation == "paired":
            self.cross_attention_layers = nn.ModuleList([
                nn.ModuleDict({
                    "ctrl_to_treat": GeneConditionCrossAttention(dim, heads, dropout),
                    "treat_to_ctrl": GeneConditionCrossAttention(dim, heads, dropout),
                    "norm_ctrl": nn.LayerNorm(dim),
                    "norm_treat": nn.LayerNorm(dim),
                    "ffn_ctrl": nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(),
                                              nn.Dropout(dropout), nn.Linear(dim * 2, dim),
                                              nn.Dropout(dropout)),
                    "ffn_treat": nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(),
                                               nn.Dropout(dropout), nn.Linear(dim * 2, dim),
                                               nn.Dropout(dropout)),
                }) for _ in range(cross_layers)
            ])
        else:
            # 3*d*hidden roughly equals the image cross-attention+FFN's 8*d*d.
            hidden = max(1, round(8 * dim / 3))
            self.fusion = PooledPairMLP(dim, hidden, cross_layers, dropout)

    def _pool(self, tokens):
        weights = self.pooling_attn(tokens).softmax(dim=1)
        return (weights * tokens).sum(dim=1)

    def forward(self, control: Optional[torch.Tensor], treatment: torch.Tensor):
        if treatment.ndim != 3 or treatment.shape[-1] != self.dim or treatment.shape[1] == 0:
            raise ValueError(f"Image treatment must have nonempty shape [B,T,{self.dim}]")
        if self.representation != "treatment":
            if (control is None or control.ndim != 3 or control.shape[-1] != self.dim
                    or control.shape[0] != treatment.shape[0] or control.shape[1] == 0):
                raise ValueError("Image control must match treatment batch/channel dimensions")
        # The OpenPhenom backbone is frozen; cached half-precision tokens may be
        # converted to the adapter dtype without requiring autocast or a GPU.
        dtype = self.projection[1].weight.dtype
        treatment = treatment.to(dtype=dtype)
        if self.representation == "treatment":
            left = right = self._pool(treatment)
        else:
            control = control.to(dtype=dtype)
            if self.representation == "paired":
                for layer in self.cross_attention_layers:
                    ctrl_out, _ = layer["ctrl_to_treat"](control, treatment)
                    control = layer["norm_ctrl"](control + ctrl_out)
                    control = layer["norm_ctrl"](control + layer["ffn_ctrl"](control))
                    treat_out, _ = layer["treat_to_ctrl"](treatment, control)
                    treatment = layer["norm_treat"](treatment + treat_out)
                    treatment = layer["norm_treat"](treatment + layer["ffn_treat"](treatment))
            left, right = self._pool(control), self._pool(treatment)
            if self.representation == "difference":
                left = right = right - left
        if self.representation != "paired":
            left, right = self.fusion(left, right)
        return self.projection(left), self.projection(right)


class RevisionConditionEncoder(nn.Module):
    """Fixed-shape conditioning and separate embeddings for Phase-1 losses.

    ``forward(ctrl_rna, treat_rna, ctrl_patches, treat_patches)`` returns:
      y: [B, 2, 256], image channels first and RNA channels last;
      pad_mask: [B, 2] bool, True means a *valid* slot in ReT;
      rna_embedding/image_embedding: [B, 256], concatenated two 128-d slots;
      rna_states/image_states: [B, 2, 128].

    Optional raw-image inference requires an explicitly injected frozen
    OpenPhenom backbone. ``encode_image_patches`` allows its output to be cached.
    No image backbone is needed for the default cached-token path.
    """

    def __init__(self, representation: str = "paired", n_genes: int = 2000,
                 n_tokens: int = 64, rna_dim: int = 256, rna_self_layers: int = 2,
                 rna_cross_layers: int = 2, rna_heads: int = 8, image_dim: int = 384,
                 image_cross_layers: int = 1, image_heads: int = 6, dropout: float = 0.1,
                 rna_difference_space: str = "input", image_backbone: Optional[nn.Module] = None):
        super().__init__()
        if representation not in REPRESENTATIONS:
            raise ValueError(f"representation must be one of {REPRESENTATIONS}")
        if rna_difference_space not in ("input", "feature"):
            raise ValueError("rna_difference_space must be 'input' or 'feature'")
        if any(value <= 0 for value in (n_genes, n_tokens, rna_dim, rna_self_layers,
                                        rna_cross_layers, rna_heads, image_dim,
                                        image_cross_layers, image_heads)):
            raise ValueError("All encoder dimensions, head counts, and layer counts must be positive")
        if rna_dim % rna_heads or image_dim % image_heads:
            raise ValueError("Each feature dimension must be divisible by its head count")
        self.representation = representation
        self.condition_dim = 256
        self.config = {
            "representation": representation, "n_genes": n_genes, "n_tokens": n_tokens,
            "rna_dim": rna_dim, "rna_self_layers": rna_self_layers,
            "rna_cross_layers": rna_cross_layers, "rna_heads": rna_heads,
            "image_dim": image_dim, "image_cross_layers": image_cross_layers,
            "image_heads": image_heads, "dropout": dropout,
            "rna_difference_space": rna_difference_space,
        }
        self.rna_encoder = RevisionRNAEncoder(representation, n_genes, n_tokens, rna_dim,
                                              rna_self_layers, rna_cross_layers, rna_heads,
                                              dropout, rna_difference_space)
        self.image_encoder = RevisionImageAdapter(representation, image_dim, image_cross_layers,
                                                 image_heads, dropout)
        self.image_backbone = image_backbone
        if self.image_backbone is not None:
            self.image_backbone.requires_grad_(False)
            self.image_backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.image_backbone is not None:
            self.image_backbone.eval()
        return self

    @torch.no_grad()
    def encode_image_patches(self, images: torch.Tensor) -> torch.Tensor:
        """Extract frozen patch tokens, excluding CLS, with no implicit AMP."""
        if self.image_backbone is None:
            raise ValueError("Raw images require an explicitly injected image_backbone")
        self.image_backbone.eval()
        if hasattr(self.image_backbone, "encoder"):
            vit = self.image_backbone.encoder.vit_backbone
        else:
            vit = self.image_backbone
        if not hasattr(vit, "forward_features"):
            raise ValueError("image_backbone must expose OpenPhenom forward_features")
        tokens = vit.forward_features(images)
        if not torch.is_tensor(tokens) or tokens.ndim != 3 or tokens.shape[1] < 2:
            raise ValueError("forward_features must return [B,1+patches,D], including CLS")
        return tokens[:, 1:, :].float()

    def forward(self, control_rna: Optional[torch.Tensor], treatment_rna: torch.Tensor,
                control_patches: Optional[torch.Tensor] = None,
                treatment_patches: Optional[torch.Tensor] = None, *,
                control_images: Optional[torch.Tensor] = None,
                treatment_images: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if treatment_patches is not None and treatment_images is not None:
            raise ValueError("Provide either treatment_patches or treatment_images, not both")
        if control_patches is not None and control_images is not None:
            raise ValueError("Provide either control_patches or control_images, not both")
        if treatment_patches is None:
            if treatment_images is None:
                raise ValueError("treatment_patches or treatment_images are required")
            treatment_patches = self.encode_image_patches(treatment_images)
        if self.representation != "treatment" and control_patches is None:
            if control_images is None:
                raise ValueError("Control image features are required for this representation")
            control_patches = self.encode_image_patches(control_images)
        if treatment_rna.shape[0] != treatment_patches.shape[0]:
            raise ValueError("RNA and image batch sizes must match")
        rna = torch.stack(self.rna_encoder(control_rna, treatment_rna), dim=1)
        image = torch.stack(self.image_encoder(control_patches, treatment_patches), dim=1)
        y = torch.cat([image, rna], dim=-1)
        return {
            "y": y,
            "pad_mask": torch.ones(y.shape[:2], dtype=torch.bool, device=y.device),
            "rna_embedding": rna.flatten(1), "image_embedding": image.flatten(1),
            "rna_states": rna, "image_states": image,
        }

    def parameter_counts(self) -> Dict[str, Dict[str, int]]:
        """Actual registered parameters, split by trainable adapters and backbone."""
        counts = {}
        for name, module in (("rna", self.rna_encoder), ("image_adapter", self.image_encoder),
                             ("image_backbone", self.image_backbone), ("total", self)):
            parameters = list(module.parameters()) if module is not None else []
            counts[name] = {
                "total": sum(parameter.numel() for parameter in parameters),
                "trainable": sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
            }
        return counts
