import torch
import torch.nn as nn
from typing import Optional


class LocalAwareLearning(nn.Module):
    def __init__(self, in_chans1: int, in_chans2: int, in_chans3: int):
        super().__init__()

        self.conv1 = nn.Conv3d(
            in_channels=in_chans1, out_channels=in_chans2, kernel_size=3, stride=2, padding=1
        )
        self.conv2 = nn.Conv3d(
            in_channels=in_chans2, out_channels=in_chans3,  kernel_size=3, stride=2, padding=1
        )
        self.conv3 = nn.Conv3d(
            in_channels=in_chans3, out_channels=in_chans3 * 2,  kernel_size=3, stride=2,  padding=1
        )

        self.attn_branch1 = nn.Sequential(
            nn.Conv3d(in_chans1, in_chans1, kernel_size=1), nn.Sigmoid(),
        )
        self.attn_branch2 = nn.Sequential(
            nn.Conv3d(in_chans2 * 2, in_chans2, kernel_size=1), nn.Sigmoid(),
        )
        self.attn_branch3 = nn.Sequential(
            nn.Conv3d(in_chans3 * 2, in_chans3, kernel_size=1), nn.Sigmoid(),
        )

    def forward(
            self, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor
    ) -> torch.Tensor:

        s1_attn = self.attn_branch1(s1)
        s1 = s1 * s1_attn
        s1 = self.conv1(s1)

        s2_concat = torch.cat((s2, s1), dim=1)
        s2_attn = self.attn_branch2(s2_concat)
        s2 = s2 * s2_attn
        s2 = self.conv2(s2)

        s3_concat = torch.cat((s3, s2), dim=1)
        s3_attn = self.attn_branch3(s3_concat)
        s3 = s3 * s3_attn
        s3 = self.conv3(s3)

        return s3
