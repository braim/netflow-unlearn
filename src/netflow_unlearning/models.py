"""MLP and FT-style numerical-feature Transformer classifiers."""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig



class MLPClassifier(nn.Module):
    """Explicit MLP replacement for the notebook's kernel-one CNN baseline."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        latent_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous, width),
                    nn.LayerNorm(width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            previous = width
        layers.extend(
            [
                nn.Linear(previous, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.GELU(),
            ]
        )
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(latent_dim, 2)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_features(self, values: torch.Tensor) -> torch.Tensor:
        return self.encoder(values)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(values))


class NumericalFeatureTokenizer(nn.Module):
    """Turn each scalar continuous feature into its own learned token."""

    def __init__(self, input_dim: int, d_token: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, d_token))
        self.bias = nn.Parameter(torch.empty(input_dim, d_token))
        nn.init.normal_(self.weight, std=0.02)
        nn.init.normal_(self.bias, std=0.02)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class NumericalFeatureTransformerClassifier(nn.Module):
    """FT-style numerical-feature Transformer for continuous/numeric-coded inputs.

    Every input is represented as a scalar here, including numeric-coded
    categories such as protocol. Each scalar receives a learned feature-specific
    projection, self-attention models cross-feature interactions, and mean
    pooling yields a fixed-size representation.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        d_token: int,
        n_heads: int,
        n_layers: int,
        ffn_factor: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.tokenizer = NumericalFeatureTokenizer(input_dim, d_token)
        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * ffn_factor,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.final_token_norm = nn.LayerNorm(d_token)
        self.encoder_out = nn.Sequential(
            nn.Linear(d_token, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(latent_dim, 2)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # TransformerEncoderLayer has already initialized its parameters.  Use
        # the same stable initialization as the MLP for the added projections.
        for module in (self.encoder_out[0], self.classifier):
            assert isinstance(module, nn.Linear)
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(self, values: torch.Tensor) -> torch.Tensor:
        tokens = self.transformer(self.tokenizer(values))
        pooled = self.final_token_norm(tokens).mean(dim=1)
        return self.encoder_out(pooled)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(values))


def build_model(name: str, input_dim: int, config: ModelConfig) -> nn.Module:
    normalized = name.strip().lower()
    if normalized == "mlp":
        return MLPClassifier(
            input_dim=input_dim,
            hidden_dims=config.mlp_hidden_dims,
            latent_dim=config.latent_dim,
            dropout=config.dropout,
        )
    if normalized == "numerical_feature_transformer":
        return NumericalFeatureTransformerClassifier(
            input_dim=input_dim,
            latent_dim=config.latent_dim,
            d_token=config.nft_d_token,
            n_heads=config.nft_heads,
            n_layers=config.nft_layers,
            ffn_factor=config.nft_ffn_factor,
            dropout=config.dropout,
        )
    raise ValueError(
        f"Unknown architecture {name!r}; choose mlp or numerical_feature_transformer"
    )


def parameter_count(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def state_nbytes(state: dict[str, torch.Tensor]) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in state.values())
