import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from Self_adaptive_Transformer import SelfAdaptiveTransformer
from Local_aware_Learning import LocalAwareLearning
from Latent_Space_aware_Learning import FactorizedBilinearPooling
from ELA import ELA


class ModalityAttentionFusion(nn.Module):

    def __init__(self, dim, num_heads=4, dropout=0.4):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, feats):
        attn_out, _ = self.self_attn(feats, feats, feats)
        feats = self.norm1(feats + attn_out)
        cross_out, _ = self.cross_attn(feats, attn_out, attn_out)
        feats = self.norm2(feats + cross_out)
        return feats.mean(dim=0)


class ResNetFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = base.conv1, base.bn1, base.relu, base.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.out_dim = 2048
        self.ela3 = ELA(in_channels=1024, phi='T')
        self.ela4 = ELA(in_channels=2048, phi='T')

    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x)

        x = self.layer2(x)
        x = self.layer3(x)

        x = self.ela3(x)
        x = self.layer4(x)
        x = self.ela4(x)

        x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        return x


class MultiModalResNet50(nn.Module):
    def __init__(self, clin_dim=6, n_classes=2, pretrained=True):
        super().__init__()
        self.resnet_us = ResNetFeatureExtractor(pretrained)
        self.resnet_xr = ResNetFeatureExtractor(pretrained)
        self.us_fusion = ModalityAttentionFusion(dim=2048)
        self.xr_fusion = ModalityAttentionFusion(dim=2048)
        self.clin_proj = nn.Sequential(
            nn.Linear(clin_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.clin_expand = nn.Linear(512, 2048)
        self.local_fusion = LocalAwareLearning(2048, 2048, 512)
        self.global_fusion = SelfAdaptiveTransformer(
            hidden_size=2048, img_size=(1, 1, 1), patch_size=(1, 1, 1),
            num_heads=4, attention_dropout_rate=0.3, window_size=(1, 1, 1)
        )
        self.fbp = FactorizedBilinearPooling(2048)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(1024, n_classes)

    def forward(self, us_imgs, xr_imgs, clin_data):
        B = us_imgs.size(0)
        us_feats = [self.resnet_us(us_imgs[:, i]) for i in range(us_imgs.size(1))]
        us_fused = self.us_fusion(torch.stack(us_feats, dim=0))  # (B,2048)

        xr_feats = [self.resnet_xr(xr_imgs[:, i]) for i in range(xr_imgs.size(1))]
        xr_fused = self.xr_fusion(torch.stack(xr_feats, dim=0))  # (B,2048)

        clin_feat = self.clin_proj(clin_data)
        clin_feat_exp = self.clin_expand(clin_feat)

        us_3d = us_fused.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        xr_3d = xr_fused.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        clin_3d = clin_feat.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        clin_exp_3d = clin_feat_exp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        local_feat = self.local_fusion(us_3d, xr_3d, clin_3d)
        global_feat = self.global_fusion(us_3d, xr_3d, clin_exp_3d)
        fused = self.fbp(local_feat, global_feat, xr_3d)

        logits = self.fc(self.dropout(fused))
        return logits
