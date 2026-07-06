import torch
import torch.nn as nn
from typing import Tuple


class MLP(nn.Module):
    """
    Three-hidden-layer MLP with a separate backbone / head split so that
    forward_embed() can return penultimate (64-d) activations for the
    contrastive IoC loss.
    """

    def __init__(self, input_dim: int, num_classes: int = 2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),       nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),        nn.ReLU(),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def forward_embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (embed, logits) where embed is the 64-d penultimate activation."""
        embed = self.backbone(x)
        return embed, self.head(embed)


def flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def flat_grads(model: nn.Module) -> torch.Tensor:
    grads = [p.grad.data.view(-1) for p in model.parameters() if p.grad is not None]
    return torch.cat(grads) if grads else torch.zeros(1)


def load_params(model: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat[offset: offset + numel].view_as(p))
        offset += numel
