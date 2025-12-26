import torch
import torch.nn.functional as F
from torch.nn import Linear


def dotProductDecoder(z, edge_label_index):
    src = z[edge_label_index[0]]
    dst = z[edge_label_index[1]]
    return (src * dst).sum(dim=-1)


class MLPDecoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.lin1 = Linear(4 * in_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, 1)

    def forward(self, z, edge_label_index):
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        h_mult = src * dst
        h_diff = torch.abs(src - dst)
        h = torch.cat([src, dst, h_mult, h_diff], dim=-1)
        h = F.relu(self.lin1(h))
        return self.lin2(h).view(-1)