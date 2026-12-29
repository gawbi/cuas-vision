"""파운데이션 모델 외형 인코더: DINOv2 + LoRA (HuggingFace transformers + peft).

기존 외형 임베딩(EmbedNet)은 32×32 크롭을 처음부터 학습하는 작은 CNN이다.
여기서는 자기지도 학습으로 1억 4천만 장 규모에서 사전학습된 ViT(DINOv2, Oquab et al., 2024)를 가져와
  - frozen : 백본은 얼리고 투영 머리(384→128)만 SupCon으로 학습
  - lora   : 자기주의의 query·value 투영에 저랭크 어댑터(LoRA, Hu et al., 2022)를 붙여 함께 학습
두 가지로 같은 SupCon 손실·같은 배치 구성으로 학습하고, 출력 128차원 임베딩을 Track Transformer 입력으로 그대로 바꿔 끼운다.

LoRA: 고정된 가중치 W(d×k)에 ΔW = B·A (B: d×r, A: r×k, r ≪ d)를 더해 W' = W + (α/r)·B·A 로 학습한다.
       r=8이면 층마다 query·value 투영에 2·(r·d + r·d) 개만 학습 → 백본 약 2,200만 개 중 0.7% 정도.

모델 카드: https://huggingface.co/facebook/dinov2-small (Apache-2.0)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import get_logger, save_json, set_seed, stable_seed
from ..data.gt_tracks import load_gt_track
from .model import supcon_loss
from .train import augment, load_crop_bank, sample_batch, to_tensor

log = get_logger()

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TINY = "tiny-random"   # 테스트·quick 프로필용: 같은 구조의 작은 무작위 DINOv2(인터넷 없이 동작 확인)


def load_backbone(name: str):
    """DINOv2 백본. name='tiny-random'이면 사전학습 없이 같은 구조의 작은 모델을 만든다."""
    from transformers import Dinov2Config, Dinov2Model

    if name == TINY:
        cfg = Dinov2Config(hidden_size=48, num_hidden_layers=2, num_attention_heads=3, intermediate_size=96,
                           image_size=112, patch_size=14)
        return Dinov2Model(cfg)
    return Dinov2Model.from_pretrained(name)


def qv_targets(model: nn.Module) -> list[str]:
    """자기주의 query·value 투영 층 이름. transformers 4.x는 query/value, 5.x는 q_proj/v_proj."""
    names = {n.rsplit(".", 1)[-1] for n, mod in model.named_modules() if isinstance(mod, nn.Linear)}
    for q, v in (("query", "value"), ("q_proj", "v_proj")):
        if q in names and v in names:
            return [q, v]
    raise ValueError(f"query/value 투영 층을 찾지 못함: {sorted(names)}")


class FoundationEmbed(nn.Module):
    """32×32 크롭(0~1) → 업샘플·정규화 → DINOv2 CLS 토큰 → 투영 머리 → 128차원 단위벡터.

    EmbedNet과 같은 입출력이라 기존 학습·임베딩·kNN 평가 코드를 그대로 쓴다.
    """

    def __init__(self, backbone_name: str = "facebook/dinov2-small", mode: str = "lora", img: int = 112,
                 lora_r: int = 8, lora_alpha: int = 16, dim: int = 128):
        super().__init__()
        assert mode in ("frozen", "lora"), mode
        assert img % 14 == 0, "DINOv2 패치 크기 14의 배수여야 함"
        self.img, self.mode = img, mode
        bb = load_backbone(backbone_name)
        for p in bb.parameters():          # 사전학습 가중치는 모두 고정
            p.requires_grad = False
        if mode == "lora":
            from peft import LoraConfig, get_peft_model

            bb = get_peft_model(bb, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                                               target_modules=qv_targets(bb), bias="none"))
        self.backbone = bb
        h = bb.config.hidden_size
        self.head = nn.Sequential(nn.Linear(h, 256), nn.GELU(), nn.Linear(256, dim))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(self.img, self.img), mode="bilinear", align_corners=False)  # 32 → 112 (8×8 패치)
        x = (x - self.mean) / self.std
        cls = self.backbone(pixel_values=x).last_hidden_state[:, 0]
        return F.normalize(self.head(cls), dim=1)

    def param_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lora = sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and "lora_" in n)
        return {"total": int(total), "trainable": int(train), "lora": int(lora), "head": int(train - lora)}

    def trainable_state(self) -> dict:
        """저장은 학습한 가중치(LoRA·머리)만 — 백본은 모델 카드에서 다시 받는다."""
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in keep}


def build(cfg: dict, mode: str) -> FoundationEmbed:
    return FoundationEmbed(cfg.get("model", "facebook/dinov2-small"), mode, cfg.get("img", 112),
                           cfg.get("lora_r", 8), cfg.get("lora_alpha", 16))


def train_foundation(m: pd.DataFrame, fold: int, mode: str, cfg: dict, out_dir: Path, device: str = "cpu") -> Path:
    """기존 train_embedder와 같은 데이터·배치·손실(class 모드 SupCon), 다른 점은 인코더와 학습률뿐."""
    dst = out_dir / f"fold{fold}.pt"
    if dst.exists():
        return dst
    seed = stable_seed("foundation", mode, fold)
    set_seed(seed)
    rng = np.random.default_rng(seed)
    train_clips = m[(m.fold != fold) & (m[f"val_of_{fold}"] == 0)].clip_id.tolist()
    bank = load_crop_bank(m, train_clips)
    net = build(cfg, mode).to(device)
    epochs, steps = cfg.get("epochs", 10), cfg.get("steps", 150)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=cfg.get("lr", 5e-4), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 5e-4), total_steps=epochs * steps)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    hist = []
    for ep in range(epochs):
        net.train()
        losses = []
        for _ in range(steps):
            idx, grp = sample_batch(bank, "class", rng)
            x = augment(to_tensor(bank["crops"][idx])).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                z = net(x)
            loss = supcon_loss(z.float(), torch.as_tensor(grp, device=device))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
        hist.append(float(np.mean(losses)))
        log.info(f"  [foundation {mode} fold{fold}] epoch {ep + 1}/{epochs} loss {hist[-1]:.3f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.trainable_state(), dst)
    save_json({"loss": hist, "n_train_crops": int(len(bank["crops"])), "params": net.param_counts(),
               "model": cfg.get("model", "facebook/dinov2-small"), "mode": mode}, out_dir / f"fold{fold}_train.json")
    return dst


@torch.no_grad()
def embed_all_gt_foundation(m: pd.DataFrame, fold: int, mode: str, cfg: dict, weights: Path, out_path: Path,
                            device: str = "cpu", bs: int = 512) -> None:
    """embed_all_gt와 같은 형식(npz, 클립별 (T,128) float16)으로 모든 클립의 GT 크롭을 임베딩."""
    if out_path.exists():
        return
    net = build(cfg, mode).to(device)
    r = net.load_state_dict(torch.load(weights, map_location=device), strict=False)
    trained = {n for n, p in net.named_parameters() if p.requires_grad}
    assert not r.unexpected_keys and not (trained & set(r.missing_keys)), "학습한 가중치를 불러오지 못함"
    net.eval()
    res = {}
    for cid in m.clip_id:
        t = load_gt_track(cid)
        e = np.zeros((len(t["frames"]), 128), np.float16)
        idx = np.where(t["present"])[0]
        for i in range(0, len(idx), bs):
            sel = idx[i:i + bs]
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                z = net(to_tensor(t["crops"][sel]).to(device))
            e[sel] = z.float().cpu().numpy().astype(np.float16)
        res[cid] = e
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **res)
