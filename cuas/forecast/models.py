"""궤적 예측 모델 (수업 12–14주: VAE, GAN, Diffusion).

공통 구조: 과거 1초 토큰열 → PastEncoder(인과 트랜스포머) → 문맥 벡터 h → 미래 10스텝(×2) 생성.
머리(head)만 바꿔 '생성 방식'의 차이만 비교한다.

- Deterministic: ŷ = MLP(h),  손실 ‖y − ŷ‖²                                      (평균 하나만 냄)
- CVAE:  ELBO = E_q[log p(y|h,z)] − β·KL(q(z|h,y) ‖ p(z|h)),  추론 때 z ~ p(z|h)     (Kingma & Welling 2014; Sohn 2015)
- GAN:   min_G max_D E[log D(x,y)] + E[log(1 − D(x,G(h,ε)))] + λ·min_k ‖y − G(h,ε_k)‖²  (variety loss, Gupta 2018)
- DDPM:  q(y_t|y_0) = N(√ᾱ_t y_0, (1−ᾱ_t)I),  손실 ‖ε − ε_θ(y_t, t, h)‖²,  DDIM으로 20스텝 샘플링   (Ho 2020; Song 2021)
- Flow matching(정류 흐름): y_t = (1−t)·ε + t·y,  손실 ‖(y − ε) − v_θ(y_t, t, h)‖²,  오일러 1스텝/10스텝 (Lipman 2023; Liu 2023)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..temporal.models import Block
from .data import IN_DIM, OBS, PRED

OUT = PRED * 2


class PastEncoder(nn.Module):
    def __init__(self, d: int = 64, layers: int = 2, heads: int = 4):
        super().__init__()
        self.inp = nn.Linear(IN_DIM, d)
        self.pos = nn.Parameter(torch.zeros(1, OBS, d))
        self.blocks = nn.ModuleList([Block(d, heads, 0.0) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, past):
        h = self.inp(past) + self.pos
        valid = torch.ones(past.shape[:2], dtype=torch.bool, device=past.device)
        for b in self.blocks:
            h = b(h, valid)
        return self.ln(h[:, -1])   # 인과 마스크의 마지막 토큰 = 과거 전체 요약


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def time_emb(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """사인파 시간 임베딩(확산·흐름 모델의 t 조건)."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * f[None] * 1000
    return torch.cat([a.sin(), a.cos()], 1)


class Deterministic(nn.Module):
    generative = False

    def __init__(self):
        super().__init__()
        self.enc, self.head = PastEncoder(), mlp(64, OUT)

    def loss(self, past, fut):
        return F.mse_loss(self.head(self.enc(past)), fut.flatten(1))

    @torch.no_grad()
    def sample(self, past, k: int = 1):
        return self.head(self.enc(past)).view(-1, 1, PRED, 2).expand(-1, k, -1, -1)


class CVAE(nn.Module):
    generative = True

    def __init__(self, zd: int = 16, beta: float = 0.5):
        super().__init__()
        self.enc, self.zd, self.beta = PastEncoder(), zd, beta
        self.prior, self.post = mlp(64, 2 * zd), mlp(64 + OUT, 2 * zd)
        self.dec = mlp(64 + zd, OUT)

    def loss(self, past, fut):
        h = self.enc(past)
        mp, lp = self.prior(h).chunk(2, 1)
        mq, lq = self.post(torch.cat([h, fut.flatten(1)], 1)).chunk(2, 1)
        z = mq + torch.randn_like(mq) * (0.5 * lq).exp()          # 재매개변수화 트릭
        rec = F.mse_loss(self.dec(torch.cat([h, z], 1)), fut.flatten(1))
        kl = 0.5 * (lp - lq + (lq.exp() + (mq - mp) ** 2) / lp.exp() - 1).sum(1).mean()
        return rec + self.beta * kl / OUT

    @torch.no_grad()
    def sample(self, past, k: int = 20):
        h = self.enc(past).repeat_interleave(k, 0)
        mp, lp = self.prior(h).chunk(2, 1)
        z = mp + torch.randn_like(mp) * (0.5 * lp).exp()
        return self.dec(torch.cat([h, z], 1)).view(-1, k, PRED, 2)


class GAN(nn.Module):
    generative = True

    def __init__(self, nz: int = 16, k_variety: int = 8, lam: float = 1.0):
        super().__init__()
        self.enc, self.nz, self.k, self.lam = PastEncoder(), nz, k_variety, lam
        self.gen = mlp(64 + nz, OUT)
        sn = nn.utils.spectral_norm   # 판별기 안정화(스펙트럴 정규화)
        self.disc = nn.Sequential(sn(nn.Linear(OBS * 2 + OUT, 256)), nn.LeakyReLU(0.2),
                                  sn(nn.Linear(256, 256)), nn.LeakyReLU(0.2), sn(nn.Linear(256, 1)))

    def generate(self, h, k):
        hh = h.repeat_interleave(k, 0)
        return self.gen(torch.cat([hh, torch.randn(hh.shape[0], self.nz, device=h.device)], 1)).view(-1, k, OUT)

    def d_loss(self, past, fut):
        with torch.no_grad():
            fake = self.generate(self.enc(past), 1)[:, 0]
        ctx = past[..., :2].flatten(1)
        real_logit = self.disc(torch.cat([ctx, fut.flatten(1)], 1))
        fake_logit = self.disc(torch.cat([ctx, fake], 1))
        return F.softplus(-real_logit).mean() + F.softplus(fake_logit).mean()

    def loss(self, past, fut):
        fakes = self.generate(self.enc(past), self.k)                   # (B,k,OUT)
        variety = ((fakes - fut.flatten(1)[:, None]) ** 2).mean(2).min(1).values.mean()
        ctx = past[..., :2].flatten(1)
        adv = F.softplus(-self.disc(torch.cat([ctx, fakes[:, 0]], 1))).mean()   # 비포화 생성자 손실
        return adv * 0.1 + self.lam * variety

    @torch.no_grad()
    def sample(self, past, k: int = 20):
        return self.generate(self.enc(past), k).view(-1, k, PRED, 2)


class DDPM(nn.Module):
    generative = True

    def __init__(self, T: int = 100, sample_steps: int = 20):
        super().__init__()
        self.enc, self.T, self.sample_steps = PastEncoder(), T, sample_steps
        self.net = mlp(OUT + 64 + 64, OUT, 384)
        s = 0.008  # 코사인 잡음 스케줄(Nichol & Dhariwal 2021)
        t = torch.linspace(0, T, T + 1) / T
        ab = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        ab = ab / ab[0]
        self.register_buffer("abar", ab[1:].clamp(1e-5, 1.0))

    def eps(self, y, t, h):
        return self.net(torch.cat([y, time_emb(t.float() / self.T), h], 1))

    def loss(self, past, fut):
        h = self.enc(past)
        y0 = fut.flatten(1)
        t = torch.randint(0, self.T, (y0.shape[0],), device=y0.device)
        e = torch.randn_like(y0)
        a = self.abar[t][:, None]
        return F.mse_loss(self.eps(a.sqrt() * y0 + (1 - a).sqrt() * e, t, h), e)

    @torch.no_grad()
    def sample(self, past, k: int = 20):
        h = self.enc(past).repeat_interleave(k, 0)
        y = torch.randn(h.shape[0], OUT, device=h.device)
        ts = torch.linspace(self.T - 1, 0, self.sample_steps).long()
        for i, t in enumerate(ts):      # DDIM(η=0) 결정론적 역과정
            tt = torch.full((h.shape[0],), int(t), device=h.device)
            a = self.abar[t]
            e = self.eps(y, tt, h)
            # 큰 t에서 √ᾱ≈0으로 나누면 오차가 폭증 → 추정 y0를 데이터 범위로 자른다(clip_denoised)
            y0 = ((y - (1 - a).sqrt() * e) / a.sqrt()).clamp(-10, 10)
            e = (y - a.sqrt() * y0) / (1 - a).sqrt().clamp(min=1e-4)
            a_prev = self.abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=h.device)
            y = a_prev.sqrt() * y0 + (1 - a_prev).sqrt() * e
        return y.view(-1, k, PRED, 2)


class FlowMatching(nn.Module):
    generative = True

    def __init__(self, sample_steps: int = 10):
        super().__init__()
        self.enc, self.sample_steps = PastEncoder(), sample_steps
        self.net = mlp(OUT + 64 + 64, OUT, 384)

    def v(self, y, t, h):
        return self.net(torch.cat([y, time_emb(t), h], 1))

    def loss(self, past, fut):
        h = self.enc(past)
        y1 = fut.flatten(1)
        y0 = torch.randn_like(y1)
        t = torch.rand(y1.shape[0], device=y1.device)
        yt = (1 - t[:, None]) * y0 + t[:, None] * y1
        return F.mse_loss(self.v(yt, t, h), y1 - y0)

    @torch.no_grad()
    def sample(self, past, k: int = 20, steps: int | None = None):
        steps = steps or self.sample_steps
        h = self.enc(past).repeat_interleave(k, 0)
        y = torch.randn(h.shape[0], OUT, device=h.device)
        for i in range(steps):           # 오일러 적분: dy/dt = v(y, t)
            t = torch.full((h.shape[0],), i / steps, device=h.device)
            y = y + self.v(y, t, h) / steps
        return y.view(-1, k, PRED, 2)


FORECASTERS = {"det": Deterministic, "cvae": CVAE, "gan": GAN, "ddpm": DDPM, "flow": FlowMatching}
