import torch
from torch import nn
from torch.nn import functional as F


class CrossDiceLoss(nn.Module):
    """Add the cross-entropy to a soft Dice loss.

    Both terms read the class logits. The Dice term is ``1 - mean(dice)``
    over the classes, computed on the softmax probabilities.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss()
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        labels = _class_indices(targets)
        cross_entropy = self.cross_entropy(logits, labels)
        return cross_entropy + _soft_dice_loss(logits, labels, self.eps)


def _class_indices(targets: torch.Tensor) -> torch.Tensor:
    """Return a ``(N, H, W)`` map of class indices."""
    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets[:, 0]
    return targets.long()


def _soft_dice_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Return one minus the mean soft Dice of every class."""
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(labels, probabilities.shape[1])
    one_hot = one_hot.permute(0, 3, 1, 2).to(dtype=probabilities.dtype)
    dims = (0, 2, 3)
    intersection = (probabilities * one_hot).sum(dim=dims)
    denominator = probabilities.sum(dim=dims) + one_hot.sum(dim=dims)
    dice = (2 * intersection + eps) / (denominator + eps)
    return 1 - dice.mean()
