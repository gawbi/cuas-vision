"""외형 임베딩 네트워크와 대조 손실 (수업 9주: 유사도 학습).

EmbedNet: 32×32 크롭 → 128차원 단위벡터. 같은 것끼리는 가깝게, 다른 것끼리는 멀게 배운다.

SupCon(지도 대조) 손실 — Khosla et al., 2020
  L = Σ_i  −1/|P(i)| Σ_{p∈P(i)} log( exp(z_i·z_p/τ) / Σ_{a≠i} exp(z_i·z_a/τ) )
  - P(i): 배치에서 i와 '같은 그룹'인 표본들. 그룹 = 클래스(class 모드) 또는 같은 클립의 가까운 시점(instance 모드)
  - instance 모드는 클래스 라벨 없이 '같은 표적인가'만 배우는 추적용 재식별(re-ID) 임베딩이 된다.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class EmbedNet(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128))  # 32→16→8→4
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True), nn.Linear(256, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,32,32) 0~1 범위 → (B,dim) L2 정규화 임베딩."""
        return F.normalize(self.head(self.features(x)), dim=1)


def supcon_loss(z: torch.Tensor, groups: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    sim = z @ z.T / tau
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)                      # 자기 자신 제외
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (groups[:, None] == groups[None, :]) & ~eye
    n_pos = pos.sum(1).clamp(min=1)
    loss = -(log_prob * pos).sum(1) / n_pos
    return loss[pos.any(1)].mean()
