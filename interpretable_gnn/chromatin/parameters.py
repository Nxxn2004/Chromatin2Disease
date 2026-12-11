"""Parameter initialization shared by the frozen contact-pair architecture."""
import torch
from torch import nn

class AdditivePairwise(nn.Module):
    def __init__(self, width=16, n=73, *, use_contact_closeness=False, share_message_weights=False):
        super().__init__()
        self.skip = nn.Embedding(3, width)
        self.left = nn.Parameter(torch.randn(3, width)*.25)
        # Use the same random sequence for the remaining layers in either configuration.
        right_init = torch.randn(3, width)*.25
        self.right = None if share_message_weights else nn.Parameter(right_init)
        self.contact_ids = nn.Embedding(n*(n-1)//2+1, width, padding_idx=0)
        nn.init.zeros_(self.contact_ids.weight)
        self.pair = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU())
        self.norm = nn.BatchNorm1d(width, affine=False)
        self.readout = nn.Linear(width, 1)
        self.use_contact_closeness = use_contact_closeness
        if use_contact_closeness:
            # Preserve all binary-model initial weights for a paired comparison.
            first = self.pair[0]
            augmented = nn.Linear(first.in_features + 1, first.out_features)
            with torch.no_grad():
                augmented.weight[:, :-1].copy_(first.weight)
                augmented.weight[:, -1].zero_()
                augmented.bias.copy_(first.bias)
            self.pair[0] = augmented
