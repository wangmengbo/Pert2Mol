"""Trainable bulk RNA and frozen OpenPhenom encoders for paired conditioning."""

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class GeneConditionCrossAttention(nn.Module):
    """Cross-attention between control and treatment gene representations."""
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Separate Q, K, V projections for cross-attention
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value):
        """
        query: [B, N_q, D] - genes from one condition (e.g., control)
        key_value: [B, N_k, D] - genes from other condition (e.g., treatment)
        """
        B, N_q, D = query.shape
        _, N_k, _ = key_value.shape

        # Generate Q from query, K and V from key_value
        q = self.q_proj(query).reshape(B, N_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(key_value).reshape(B, N_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(key_value).reshape(B, N_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Cross-attention via memory-efficient SDPA
        # This replaces manual matmul/softmax which caches the huge NxN matrix for backward pass
        dropout_p = self.dropout.p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout_p
        )  # [B, num_heads, N_q, head_dim]

        out = out.transpose(1, 2).reshape(B, N_q, D)  # [B, N_q, D]

        return self.out_proj(out), None


class BulkRNAEncoder(nn.Module):
    """
    Fully trainable RNA encoder for bulk RNA-seq (HVG-filtered).

    Architecture
    ------------
    Gene expression [B, n_genes]
      → MLP tokenizer  → [B, n_tokens, d_model]
      → Self-attention  → [B, n_tokens, d_model]
      (applied independently to control and treatment)
      → Bidirectional cross-attention (control ↔ treatment)
      → Attention pooling → [B, d_model]
      → Projection       → [B, output_dim // 2]  per condition

    Designed to replace ScFoundationRNAEncoder with a lighter, fully
    trainable encoder that learns directly from bulk expression data.
    Same interface: forward(ctrl_rna, treat_rna, return_separate=True).
    """

    def __init__(
        self,
        n_genes: int = 2000,
        n_tokens: int = 64,
        d_model: int = 256,
        n_self_attn_layers: int = 2,
        num_cross_attn_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        output_dim: int = 256,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.n_tokens = n_tokens
        self.d_model = d_model

        # --- Tokenizer: project gene vector into a sequence of pseudo-tokens ---
        self.tokenizer = nn.Sequential(
            nn.Linear(n_genes, n_tokens * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.token_norm = nn.LayerNorm(d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)

        # --- Self-attention blocks (shared for ctrl and treat) ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads,
            dim_feedforward=d_model * 4, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.self_attention = nn.TransformerEncoder(
            encoder_layer, num_layers=n_self_attn_layers,
        )

        # --- Bidirectional cross-attention (control ↔ treatment) ---
        self.cross_attention_layers = nn.ModuleList([
            nn.ModuleDict({
                'ctrl_to_treat': GeneConditionCrossAttention(d_model, num_heads, dropout),
                'treat_to_ctrl': GeneConditionCrossAttention(d_model, num_heads, dropout),
                'norm_ctrl':     nn.LayerNorm(d_model),
                'norm_treat':    nn.LayerNorm(d_model),
                'ffn_ctrl': nn.Sequential(
                    nn.Linear(d_model, d_model * 4), nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 4, d_model), nn.Dropout(dropout),
                ),
                'ffn_treat': nn.Sequential(
                    nn.Linear(d_model, d_model * 4), nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 4, d_model), nn.Dropout(dropout),
                ),
            }) for _ in range(num_cross_attn_layers)
        ])

        # --- Attention pooling ---
        self.pooling_attn = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Tanh(),
        )

        # --- Projection heads (separate for ctrl and treat) ---
        proj_dim = output_dim // 2
        self.control_projector = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, proj_dim),
            nn.Dropout(dropout),
            nn.LayerNorm(proj_dim),
        )
        self.treatment_projector = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, proj_dim),
            nn.Dropout(dropout),
            nn.LayerNorm(proj_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """[B, n_genes] → [B, n_tokens, d_model]"""
        h = self.tokenizer(x)
        h = h.view(h.shape[0], self.n_tokens, self.d_model)
        return self.token_norm(h) + self.pos_embed

    def _apply_cross_attention(
        self, ctrl: torch.Tensor, treat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer in self.cross_attention_layers:
            ctrl_out, _  = layer['ctrl_to_treat'](ctrl, treat)
            ctrl          = layer['norm_ctrl'](ctrl + ctrl_out)
            ctrl          = layer['norm_ctrl'](ctrl + layer['ffn_ctrl'](ctrl))

            treat_out, _ = layer['treat_to_ctrl'](treat, ctrl)
            treat         = layer['norm_treat'](treat + treat_out)
            treat         = layer['norm_treat'](treat + layer['ffn_treat'](treat))
        return ctrl, treat

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        """Attention pool [B, T, D] → [B, D]."""
        w = F.softmax(self.pooling_attn(x), dim=1)
        return (x * w).sum(dim=1)

    def forward(
        self,
        control_rna: torch.Tensor,
        treatment_rna: torch.Tensor,
        return_separate: bool = True,
    ):
        """
        Args:
            control_rna:   [B, n_genes]  log1p-normalized HVG expression.
            treatment_rna: [B, n_genes]  same format.
            return_separate: True → (ctrl_emb, treat_emb) each [B, output_dim//2]
        """
        ctrl_tokens  = self._tokenize(control_rna)
        treat_tokens = self._tokenize(treatment_rna)

        ctrl_tokens  = self.self_attention(ctrl_tokens)
        treat_tokens = self.self_attention(treat_tokens)

        ctrl_cross, treat_cross = self._apply_cross_attention(
            ctrl_tokens, treat_tokens
        )

        ctrl_pooled  = self._pool(ctrl_cross)
        treat_pooled = self._pool(treat_cross)

        if return_separate:
            return (
                self.control_projector(ctrl_pooled),
                self.treatment_projector(treat_pooled),
            )
        combined = torch.cat([ctrl_pooled, treat_pooled], dim=-1)
        proj_dim = self.output_dim // 2
        out = torch.cat([
            self.control_projector(ctrl_pooled),
            self.treatment_projector(treat_pooled),
        ], dim=-1)
        return out

    @classmethod
    def load_pretrained_weights(cls, model: "BulkRNAEncoder",
                                checkpoint_path: str):
        """Load Phase-1-pretrained weights."""
        state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
        print(f"[BulkRNAEncoder] Loaded pretrained weights from {checkpoint_path}")
        return model


class OpenPhenomImageEncoder(nn.Module):
    """
    CellPainting image encoder backed by the Recursion OpenPhenom
    CA-MAE ViT-S/16 model (channel-agnostic masked autoencoder).

    Architecture (mirrors ScFoundationRNAEncoder)
    -----------------------------------------------
    OpenPhenom ViT-S/16 (frozen)
        → ctrl_patches [B, T, vit_dim]   (T = 256*C patch tokens, no CLS)
        → treat_patches [B, T, vit_dim]
    Bidirectional cross-attention adapter (trainable)
        ctrl_patches ←→ treat_patches   (learns morphological Δ due to drug)
    Attention pooling → [B, vit_dim]
    Projection MLP   → [B, output_dim]

    The cross-attention operates on raw patch tokens, not the collapsed
    mean-pooled predict() output — so relative morphological changes between
    control and treatment wells remain informative even under domain shift.

    Args:
        output_dim:            Output embedding dimension.  Default 128.
        freeze_backbone:       Freeze ViT weights.  Default True.
        num_heads:             Attention heads for cross-attention.  Default 6
                               (384 / 6 = 64 per head for ViT-S).
        num_cross_attn_layers: Number of bidirectional cross-attention layers.
        dropout:               Dropout rate.
        openpheom_repo:        HuggingFace repo ID.
        cache_dir:             Optional local HuggingFace cache directory.
    """

    def __init__(
        self,
        output_dim: int = 128,
        freeze_backbone: bool = True,
        num_heads: int = 6,
        num_cross_attn_layers: int = 1,
        dropout: float = 0.1,
        openpheom_repo: str = "recursionpharma/OpenPhenom",
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.output_dim = output_dim

        self.backbone, vit_dim = self._load_openpheom(openpheom_repo, cache_dir)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        self.vit_dim = vit_dim   # 384 for ViT-S/16

        # Ensure num_heads divides vit_dim evenly
        if vit_dim % num_heads != 0:
            num_heads = 6 if vit_dim % 6 == 0 else 1
        self.num_heads = num_heads

        # Bidirectional cross-attention adapter (mirrors RNA encoder)
        self.cross_attention_layers = nn.ModuleList([
            nn.ModuleDict({
                'ctrl_to_treat': GeneConditionCrossAttention(vit_dim, num_heads, dropout),
                'treat_to_ctrl': GeneConditionCrossAttention(vit_dim, num_heads, dropout),
                'norm_ctrl':   nn.LayerNorm(vit_dim),
                'norm_treat':  nn.LayerNorm(vit_dim),
                'ffn_ctrl': nn.Sequential(
                    nn.Linear(vit_dim, vit_dim * 2), nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(vit_dim * 2, vit_dim), nn.Dropout(dropout),
                ),
                'ffn_treat': nn.Sequential(
                    nn.Linear(vit_dim, vit_dim * 2), nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(vit_dim * 2, vit_dim), nn.Dropout(dropout),
                ),
            }) for _ in range(num_cross_attn_layers)
        ])

        # Attention pooling (same pattern as RNA encoder)
        self.pooling_attn = nn.Sequential(
            nn.Linear(vit_dim, 1),
            nn.Tanh(),
        )

        # Projection head
        self.projection = nn.Sequential(
            nn.LayerNorm(vit_dim),
            nn.Linear(vit_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    @staticmethod
    def _load_openpheom(repo: str, cache_dir: Optional[str]):
        """
        Load OpenPhenom from HuggingFace via the transformers AutoModel API.
        Returns (backbone_module, embed_dim).
        """
        try:
            from transformers import AutoModel, AutoConfig
            cfg   = AutoConfig.from_pretrained(repo, cache_dir=cache_dir,
                                               trust_remote_code=True)
            model = AutoModel.from_pretrained(repo, cache_dir=cache_dir,
                                              trust_remote_code=True)
            embed_dim = getattr(cfg, "hidden_size",
                         getattr(cfg, "embed_dim", 384))   # ViT-S/16 = 384
            return model, embed_dim
        except Exception as e:
            raise RuntimeError(
                f"Failed to load OpenPhenom from HuggingFace ({repo}). "
                f"Ensure `transformers` is installed and internet access is available, "
                f"or set TRANSFORMERS_OFFLINE=1 with a local cache.\n"
                f"Original error: {e}"
            )

    def _encode_patches(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract patch-level tokens from the frozen ViT backbone.
        Bypasses input_norm + mean-pooling to preserve per-patch detail.

        Returns:
            [B, T, vit_dim]  where T = number of patch tokens (no CLS).
        """
        backbone_frozen = all(not p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(not backbone_frozen):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # forward_features returns [B, 1+T, D] (CLS + patch tokens)
                X = self.backbone.encoder.vit_backbone.forward_features(images)
        # Skip CLS token, cast to float32
        return X[:, 1:, :].float()   # [B, T, D]

    def _apply_cross_attention(
        self, ctrl: torch.Tensor, treat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bidirectional cross-attention between ctrl and treat patch sequences."""
        for layer in self.cross_attention_layers:
            ctrl_out, _  = layer['ctrl_to_treat'](ctrl, treat)
            ctrl          = layer['norm_ctrl'](ctrl + ctrl_out)
            ctrl          = layer['norm_ctrl'](ctrl + layer['ffn_ctrl'](ctrl))

            treat_out, _ = layer['treat_to_ctrl'](treat, ctrl)
            treat         = layer['norm_treat'](treat + treat_out)
            treat         = layer['norm_treat'](treat + layer['ffn_treat'](treat))
        return ctrl, treat

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        """Attention pool [B, T, D] → [B, D]."""
        attn = self.pooling_attn(x)          # [B, T, 1]
        attn = torch.softmax(attn, dim=1)    # normalise over T
        return (attn * x).sum(dim=1)         # [B, D]

    def forward(
        self,
        ctrl_images: torch.Tensor,
        treat_images: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            ctrl_images:  [B, C, H, W]  DMSO-treated well images.
            treat_images: [B, C, H, W]  Drug-treated well images.
        Returns:
            (ctrl_emb [B, output_dim], treat_emb [B, output_dim])
        """
        ctrl_patches  = self._encode_patches(ctrl_images)    # [B, T, D]
        treat_patches = self._encode_patches(treat_images)   # [B, T, D]

        # Cross-attention in bfloat16 to trigger FlashAttention
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctrl_cross, treat_cross = self._apply_cross_attention(
                ctrl_patches, treat_patches
            )
            ctrl_pooled  = self._pool(ctrl_cross)
            treat_pooled = self._pool(treat_cross)

        ctrl_pooled  = ctrl_pooled.float()
        treat_pooled = treat_pooled.float()

        return self.projection(ctrl_pooled), self.projection(treat_pooled)

    @classmethod
    def load_pretrained_weights(cls, model: "OpenPhenomImageEncoder",
                                checkpoint_path: str):
        """Load Phase-1-pretrained adapter + projection weights."""
        state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(
            {k: v for k, v in state.items()
             if not k.startswith("backbone.")},
            strict=False,
        )
        print(f"[OpenPhenomImageEncoder] Loaded pretrained adapter weights from {checkpoint_path}")
        return model
