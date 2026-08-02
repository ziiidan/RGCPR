from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class TinyPromptBackbone(nn.Module):
    """Injectable CPU test backbone; never used by formal CIFAR configurations."""

    def __init__(self, input_shape: tuple[int, ...], hidden_dim: int, seed: int = 1):
        super().__init__()
        input_dim = 1
        for value in input_shape:
            input_dim *= value
        generator = torch.Generator().manual_seed(seed)
        weight = torch.randn(input_dim, hidden_dim, generator=generator) / input_dim**0.5
        self.register_buffer("weight", weight)
        self.hidden_dim = hidden_dim

    def forward_features(
        self,
        images: torch.Tensor,
        prompt_blocks: Sequence[torch.Tensor] = (),
    ) -> torch.Tensor:
        features = images.flatten(1) @ self.weight
        for block in prompt_blocks:
            features = features + block.mean(dim=(0, 1))
        return torch.tanh(features)

    def forward_unprompted(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_features(images, ())


class TorchvisionViTPromptBackbone(nn.Module):
    """Frozen torchvision ViT-B/16 with deep prompt-token injection."""

    def __init__(self, weights_policy: str, allow_download: bool):
        super().__init__()
        from torchvision.models import ViT_B_16_Weights, vit_b_16

        if weights_policy == "none":
            weights = None
        elif weights_policy == "default":
            weights = ViT_B_16_Weights.DEFAULT
        else:
            weights = ViT_B_16_Weights.IMAGENET1K_V1
        if weights is not None and not allow_download:
            from pathlib import Path
            from urllib.parse import urlparse

            checkpoint = (
                Path(torch.hub.get_dir())
                / "checkpoints"
                / Path(urlparse(weights.url).path).name
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Pretrained ViT weights are not cached at {checkpoint}; "
                    "set allow_weight_download=true or stage the checkpoint"
                )
        self.model = vit_b_16(weights=weights)
        self.hidden_dim = int(self.model.hidden_dim)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True) -> "TorchvisionViTPromptBackbone":
        super().train(False)
        self.model.eval()
        return self

    def forward_features(
        self,
        images: torch.Tensor,
        prompt_blocks: Sequence[torch.Tensor] = (),
        prompt_layers: Sequence[int] = (4, 5, 6),
    ) -> torch.Tensor:
        model = self.model
        tokens = model._process_input(images)
        batch_size = tokens.shape[0]
        cls = model.class_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = model.encoder.dropout(tokens + model.encoder.pos_embedding)
        layer_to_prompt = {layer: index for index, layer in enumerate(prompt_layers)}
        for layer_index, layer in enumerate(model.encoder.layers):
            if layer_index in layer_to_prompt and prompt_blocks:
                prompt_index = layer_to_prompt[layer_index]
                injected = torch.cat(
                    [block[prompt_index] for block in prompt_blocks], dim=0
                )
                injected = injected.unsqueeze(0).expand(batch_size, -1, -1)
                prompt_count = injected.shape[1]
                prompted = torch.cat([tokens[:, :1], injected, tokens[:, 1:]], dim=1)
                prompted = layer(prompted)
                tokens = torch.cat(
                    [prompted[:, :1], prompted[:, 1 + prompt_count :]], dim=1
                )
            else:
                tokens = layer(tokens)
        return model.encoder.ln(tokens)[:, 0]

    def forward_unprompted(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_features(images, ())
