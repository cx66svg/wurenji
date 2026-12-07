"""Compact fully convolutional descriptor for matching local aerial crops."""

import torch
from torch import nn
from torch.nn import functional as F


VIEW_SIZE = 64
FEATURE_STRIDE = 8
WINDOW = 4


class PatchDescriptor(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for incoming, outgoing, kernel, stride in (
            (3, 16, 5, 2), (16, 24, 3, 2), (24, 40, 3, 2), (40, 48, 3, 1),
        ):
            layers.extend((
                nn.Conv2d(incoming, outgoing, kernel, stride, kernel // 2, bias=False),
                nn.BatchNorm2d(outgoing),
                nn.SiLU(),
            ))
        self.encoder = nn.Sequential(*layers)

    def dense(self, pixels):
        tokens = self.encoder(pixels)
        cells = F.avg_pool2d(tokens, WINDOW // 2, stride=1)
        half = WINDOW // 2
        quadrants = (
            cells[..., :-half, :-half], cells[..., :-half, half:],
            cells[..., half:, :-half], cells[..., half:, half:],
        )
        pooled = F.normalize(sum(quadrants), dim=1)
        spatial = F.normalize(torch.cat(quadrants, dim=1), dim=1)
        return torch.cat((0.8 * pooled, 0.6 * spatial), dim=1)

    def forward(self, pixels):
        dense = self.dense(pixels)
        return dense[:, :, dense.shape[-2] // 2, dense.shape[-1] // 2]


def pixels_from_bgr(batch, device):
    batch = torch.from_numpy(batch).to(device)
    return batch.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
