import torch
import torch.nn as nn
import torch.nn.functional as F

class FactorizedBilinearPooling(nn.Module):

    def __init__(self, channels: int, debug: bool = False):
        super().__init__()
        self.channels = channels
        self.debug = debug

        self.adaptive_avg_pool3d = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.avgpool = nn.AvgPool3d(kernel_size=2, stride=2)

    def _ensure_5d(self, tensor: torch.Tensor) -> torch.Tensor:

        if tensor.ndim == 2:

            tensor = tensor[:, :, None, None, None]
        elif tensor.ndim == 3:

            tensor = tensor[:, :, :, None, None]
        elif tensor.ndim == 4:

            tensor = tensor[:, :, None, :, :]
        elif tensor.ndim != 5:
            raise ValueError(f"Unsupported tensor dimension: {tensor.ndim}.")
        return tensor

    def forward(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            z: torch.Tensor
    ) -> torch.Tensor:

        x_5d = self._ensure_5d(x)
        y_5d = self._ensure_5d(y)
        z_5d = self._ensure_5d(z)


        if self.debug:
            print(f"[FBP] Input shapes: x={tuple(x_5d.shape)}, y={tuple(y_5d.shape)}, z={tuple(z_5d.shape)}")


        batch_size, channels, depth, height, width = x_5d.size()

        x_pooled_adaptive = self.adaptive_avg_pool3d(x_5d)
        y_pooled_adaptive = self.adaptive_avg_pool3d(y_5d)
        z_pooled_adaptive = self.adaptive_avg_pool3d(z_5d)

        if min(depth, height, width) >= 2:
            x_pooled_avg = self.avgpool(x_5d)
            y_pooled_avg = self.avgpool(y_5d)
            z_pooled_avg = self.avgpool(z_5d)
        else:
            x_pooled_avg = x_pooled_adaptive
            y_pooled_avg = y_pooled_adaptive
            z_pooled_avg = z_pooled_adaptive

        x_combined = x_pooled_adaptive + x_pooled_avg
        y_combined = y_pooled_adaptive + y_pooled_avg
        z_combined = z_pooled_adaptive + z_pooled_avg

        x_flat = x_combined.view(batch_size, channels, -1)
        y_flat = y_combined.view(batch_size, channels, -1)
        z_flat = z_combined.view(batch_size, channels, -1)

        xy = x_flat + y_flat
        xz = x_flat + z_flat
        yz = y_flat + z_flat

        outer_xy = torch.einsum('bci,bcj->bcij', xy, xy)
        outer_xz = torch.einsum('bci,bcj->bcij', xz, xz)
        outer_yz = torch.einsum('bci,bcj->bcij', yz, yz)

        outer_combined = outer_xy + outer_yz + outer_xz
        outer_flat = outer_combined.view(batch_size, channels, -1)


        feature_aggregated = outer_flat.sum(dim=2)
        feature_normalized = F.normalize(feature_aggregated, dim=-1)

        if self.debug:
            print(f"[FBP] Output shape: {tuple(feature_normalized.shape)}")

        return feature_normalized

