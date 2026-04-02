from __future__ import annotations
import math
import torch
import torch.nn as nn
from einops import rearrange
from torch import einsum
from typing import Tuple



ACT2FN = {
    "gelu": torch.nn.functional.gelu,
    "relu": torch.nn.functional.relu
}

def get_relative_distances(window_size: Tuple[int, int, int]) -> torch.Tensor:

    indices = torch.tensor([
        [x, y, z]
        for x in range(window_size[0])
        for y in range(window_size[1])
        for z in range(window_size[2])
    ])
    distances = indices[None, :, :] - indices[:, None, :]
    return distances


class Mlp(nn.Module):

    def __init__(self, hidden_size: int, mlp_dim: int, dropout_rate: float):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class PositionEmbedding(nn.Module):

    def __init__(self, hidden_size: int, img_size: Tuple[int, int, int],
                 patch_size: Tuple[int, int, int], types: int = 0):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.types = types

        if types == 0:
            seq_len = (img_size[0] // patch_size[0]) * \
                      (img_size[1] // patch_size[1]) * \
                      (img_size[2] // patch_size[2])
        elif types == 1:
            seq_len = (img_size[1] // patch_size[1]) * \
                      (img_size[2] // patch_size[2])
        elif types == 2:
            seq_len = (img_size[0] // patch_size[0])
        else:
            raise ValueError(f"Invalid embedding type: {types}, only 0/1/2 supported")

        self.position_embeddings = nn.Parameter(
            torch.zeros(1, seq_len, hidden_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return x + self.position_embeddings


class WindowAttention(nn.Module):


    def __init__(self, dim: int, heads: int, head_dim: int,
                 window_size: Tuple[int, int, int], relative_pos_embedding: bool):
        super().__init__()
        self.inner_dim = head_dim * heads

        self.heads = heads
        self.scale = head_dim ** -0.5
        self.window_size = window_size
        self.relative_pos_embedding = relative_pos_embedding

        self.to_qkv = nn.Linear(dim, self.inner_dim * 3, bias=False)

        if self.relative_pos_embedding:
            self.relative_indices = get_relative_distances(window_size)
            min_indice = self.relative_indices.min()
            self.relative_indices += (-min_indice)
            max_indice = self.relative_indices.max().item()
            self.pos_embedding = nn.Parameter(
                torch.randn(max_indice + 1, max_indice + 1, max_indice + 1)
            )
        else:
            self.pos_embedding = nn.Parameter(
                torch.randn(window_size[0] * window_size[1] * window_size[2],
                            window_size[0] * window_size[1] * window_size[2])
            )


        self.to_out = nn.Linear(self.inner_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        b, D, H, W, _ = x.shape
        heads = self.heads

        wd, wh, ww = self.window_size

        if (D < wd or H < wh or W < ww or
                D % wd != 0 or H % wh != 0 or W % ww != 0):
            q, _, _ = self.to_qkv(x).chunk(3, dim=-1)
            return self.to_out(q)

        q, k, v = self.to_qkv(x).chunk(3, dim=-1)

        nwd = D // wd
        nwh = H // wh
        nww = W // ww

        q, k, v = map(
            lambda t: rearrange(
                t,
                'b (nwd wd) (nwh wh) (nww ww) (h d) -> b h (nwd nwh nww) (wd wh ww) d',
                h=heads, nwd=nwd, nwh=nwh, nww=nww, wd=wd, wh=wh, ww=ww
            ),
            (q, k, v)
        )

        dots = einsum('b h w i d, b h w j d -> b h w i j', q, k) * self.scale

        if self.relative_pos_embedding:
            dots = dots + self.pos_embedding[
                self.relative_indices[:, :, 0],
                self.relative_indices[:, :, 1],
                self.relative_indices[:, :, 2]
            ]

        attn = dots.softmax(dim=-1)
        out = einsum('b h w i j, b h w j d -> b h w i d', attn, v)

        out = rearrange(
            out,
            'b h (nwd nwh nww) (wd wh ww) d -> b (nwd wd) (nwh wh) (nww ww) (h d)',
            h=heads, nwd=nwd, nwh=nwh, nww=nww, wd=wd, wh=wh, ww=ww
        )

        return self.to_out(out)

class Attention(nn.Module):

    def __init__(self, hidden_size: int, num_heads: int, attention_dropout_rate: float):
        super().__init__()
        self.num_attention_heads = num_heads
        self.attention_head_size = int(hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.out = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(attention_dropout_rate)
        self.proj_dropout = nn.Dropout(attention_dropout_rate)

        self.softmax = nn.Softmax(dim=-1)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:

        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor, attention: bool = False) -> torch.Tensor:

        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)

        if attention:
            return attention_output, attention_probs
        return attention_output

class SelfAdaptiveAttention(nn.Module):

    def __init__(self, hidden_size: int, img_size: Tuple[int, int, int],
                 patch_size: Tuple[int, int, int], num_heads: int,
                 attention_dropout_rate: float, window_size: Tuple[int, int, int],
                 pos_embedding: bool = True):
        super().__init__()
        # Per-modality self-attention (Clinical/X-ray/US)
        self.attention_clinical = Attention(
            hidden_size=hidden_size, num_heads=num_heads, attention_dropout_rate=attention_dropout_rate
        )
        self.attention_xray = Attention(
            hidden_size=hidden_size, num_heads=num_heads, attention_dropout_rate=attention_dropout_rate
        )
        self.attention_us = Attention(
            hidden_size=hidden_size, num_heads=num_heads, attention_dropout_rate=attention_dropout_rate
        )

        self.window_attention = WindowAttention(
            dim=hidden_size,  heads=num_heads, head_dim=hidden_size // num_heads,
            window_size=window_size, relative_pos_embedding=True
        )

        self.channel_softmax = nn.Softmax(dim=-1)
        self.is_position = pos_embedding

        if pos_embedding:

            self.pos_embedding_clinical = PositionEmbedding(
                hidden_size, img_size=img_size, patch_size=patch_size, types=0
            )

            self.pos_embedding_xray = PositionEmbedding(
                hidden_size, img_size=img_size, patch_size=patch_size, types=0
            )

    def forward(self, clinical: torch.Tensor, xray: torch.Tensor, us: torch.Tensor) -> torch.Tensor:

        B, C, D, H, W = clinical.shape

        w = clinical + xray + us

        clinical_1d = rearrange(clinical, "b c d h w -> b (d h w) c")
        xray_1d = rearrange(xray, "b c d h w -> b (d h w) c")
        us_1d = rearrange(us, "b c d h w -> b (d h w) c")
        w = w.permute(0, 2, 3, 4, 1)

        if self.is_position:
            clinical_1d = self.pos_embedding_clinical(clinical_1d)
            xray_1d = self.pos_embedding_xray(xray_1d)
            us_1d = self.pos_embedding_xray(us_1d)

        clinical_1d = self.attention_clinical(clinical_1d)
        xray_1d = self.attention_xray(xray_1d)
        us_1d = self.attention_us(us_1d)

        w = self.window_attention(w)

        w = rearrange(w, "b d h w c -> b (d h w) c", d=D, h=H, w=W)  # (B,1,C)

        h = self.channel_softmax(clinical_1d * xray_1d) * w
        h = self.channel_softmax(h)
        out = (h * us_1d) * w
        return out

class SelfAdaptiveTransformer(nn.Module):

    def __init__(self, hidden_size: int = 128,
                 img_size: Tuple[int, int, int] = (128, 128, 128),
                 patch_size: Tuple[int, int, int] = (8, 8, 8),
                 num_heads: int = 4,
                 attention_dropout_rate: float = 0.2,
                 window_size: Tuple[int, int, int] = (4, 4, 4)):
        super().__init__()
        self.mda = SelfAdaptiveAttention(
            hidden_size=hidden_size, img_size=img_size,
            patch_size=patch_size,  num_heads=num_heads,
            attention_dropout_rate=attention_dropout_rate,
            window_size=window_size, pos_embedding=True
        )
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mlp = Mlp(
            hidden_size=hidden_size, mlp_dim=hidden_size * 2, dropout_rate=0.2
        )

    def forward(self, clinical: torch.Tensor, xray: torch.Tensor, us: torch.Tensor) -> torch.Tensor:

        B, C, D, H, W = clinical.shape

        clinical_tok = rearrange(clinical, "b c d h w -> b (d h w) c")
        xray_tok = rearrange(xray, "b c d h w -> b (d h w) c")
        us_tok = rearrange(us, "b c d h w -> b (d h w) c")

        clinical_tok = self.norm(clinical_tok)
        xray_tok = self.norm(xray_tok)
        us_tok = self.norm(us_tok)

        h_tok = clinical_tok + xray_tok + us_tok

        clinical_5d = rearrange(clinical_tok, "b (d h w) c -> b c d h w", d=D, h=H, w=W)
        xray_5d = rearrange(xray_tok, "b (d h w) c -> b c d h w", d=D, h=H, w=W)
        us_5d = rearrange(us_tok, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        x1_tok = self.mda(clinical_5d, xray_5d, us_5d)

        x2_tok = h_tok + x1_tok
        out_tok = self.norm(x2_tok)
        out_tok = self.mlp(out_tok)
        out_tok = x2_tok + out_tok

        out_5d = rearrange(out_tok, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        return out_5d

