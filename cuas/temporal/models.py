"""시공간 식별 모델들 (수업 10–11주: Vision Transformer, Einops 실습).

모든 모델은 같은 토큰열 x(B,T,F)를 받아 '매 시점까지 본 정보로' 클래스 로짓(B,T,C)을 낸다(인과적).
→ 한 번의 전방 계산으로 0.1초, 0.5초, … 9초 시점의 판단을 모두 얻어 'time-to-decision' 곡선을 그린다.

- FrameMLP     : 현재 토큰만 본다(단일 프레임 기준선). 평가 때 확률을 누적 평균하면 '투표' 기준선.
- MeanPool     : 토큰을 MLP로 변환 후 누적 평균(순서 무시) → 시간 순서가 필요한지 가르는 대조군.
- GRUNet       : 순환 신경망 기준선.
- TrackTransformer : 인과 마스크 다중 헤드 자기주의(MHSA)를 einops로 직접 구현.
    Attention(Q,K,V) = softmax(QKᵀ/√d_k + M) V,   M_ij = −∞ (j > i 이거나 토큰 j가 결측)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.1):
        super().__init__()
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None  # 시각화용(평가 때만 저장)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, keep_attn: bool = False) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = rearrange(self.qkv(x), "b t (three h d) -> three b h t d", three=3, h=self.h)
        att = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(self.dk)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        allowed = causal[None] & (valid[:, None, :] | torch.eye(T, dtype=torch.bool, device=x.device)[None])
        att = att.masked_fill(~allowed[:, None], float("-inf"))
        att = att.softmax(-1)
        if keep_attn:
            self.last_attn = att.detach()
        out = torch.einsum("bhij,bhjd->bhid", self.drop(att), v)
        return self.proj(rearrange(out, "b h t d -> b t (h d)"))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, x, valid, keep_attn=False):
        x = x + self.attn(self.ln1(x), valid, keep_attn)        # Pre-LN 잔차 구조
        return x + self.mlp(self.ln2(x))


def _with_flag(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """결측 토큰은 0으로 지우고 '관측됨' 표시 채널을 붙인다."""
    return torch.cat([x * valid[..., None], valid[..., None].float()], -1)


class TrackTransformer(nn.Module):
    def __init__(self, in_dim: int, n_cls: int, d: int = 128, layers: int = 4, heads: int = 4, max_len: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim + 1, d)
        self.pos = nn.Embedding(max_len, d)   # 트랙 시작 후 경과 시간(0.1초 단위) 임베딩
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_cls)
        self.max_len = max_len

    def forward(self, x, valid, keep_attn: bool = False):
        T = x.shape[1]
        h = self.inp(_with_flag(x, valid)) + self.pos(torch.arange(T, device=x.device).clamp(max=self.max_len - 1))[None]
        for blk in self.blocks:
            h = blk(h, valid, keep_attn)
        return self.head(self.ln(h))

    def attention_maps(self):
        return [b.attn.last_attn for b in self.blocks]


class GRUNet(nn.Module):
    def __init__(self, in_dim: int, n_cls: int, hidden: int = 256, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(in_dim + 1, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, n_cls))

    def forward(self, x, valid, keep_attn=False):
        return self.head(self.gru(_with_flag(x, valid))[0])


def _mlp(i, h, o, dropout=0.1):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class MeanPool(nn.Module):
    def __init__(self, in_dim: int, n_cls: int, hidden: int = 640, out: int = 256):
        super().__init__()
        self.phi = _mlp(in_dim + 1, hidden, out)
        self.head = nn.Sequential(nn.LayerNorm(out), nn.Linear(out, 256), nn.GELU(), nn.Linear(256, n_cls))

    def forward(self, x, valid, keep_attn=False):
        z = self.phi(_with_flag(x, valid)) * valid[..., None]
        cnt = valid.float().cumsum(1).clamp(min=1)[..., None]
        return self.head(z.cumsum(1) / cnt)   # 누적 평균: 순서를 섞어도 결과가 같다


class FrameMLP(nn.Module):
    def __init__(self, in_dim: int, n_cls: int, hidden: int = 640, out: int = 256):
        super().__init__()
        self.net = nn.Sequential(_mlp(in_dim + 1, hidden, out), nn.LayerNorm(out), nn.Linear(out, 256), nn.GELU(),
                                 nn.Linear(256, n_cls))

    def forward(self, x, valid, keep_attn=False):
        return self.net(_with_flag(x, valid))


MODELS = {"frame": FrameMLP, "meanpool": MeanPool, "gru": GRUNet, "transformer": TrackTransformer}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
