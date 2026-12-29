"""외형 임베딩 학습 — fold마다 학습 fold의 클립으로만 학습(테스트 클립은 보지 않음).

mode='class'    : 같은 클래스 = 양성(SupCon). 식별에 유리한 임베딩.
mode='instance' : 같은 클립의 ±1초 이내 크롭 = 양성. 클래스 정보 없이 '같은 표적' 재식별.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..common import CLASS_TO_ID, get_logger, save_json, set_seed, stable_seed
from ..data.gt_tracks import load_gt_track
from .model import EmbedNet, supcon_loss

log = get_logger()


def load_crop_bank(m: pd.DataFrame, clips: list[str]) -> dict:
    """GT 궤적 캐시에서 크롭 은행을 만든다: crops(N,32,32,3), clip(N,), step(N,), cls(N,)."""
    crops, clip_idx, steps, cls = [], [], [], []
    meta = m.set_index("clip_id")
    for ci, cid in enumerate(clips):
        t = load_gt_track(cid)
        idx = np.where(t["present"])[0]
        crops.append(t["crops"][idx]); steps.append(idx)
        clip_idx.append(np.full(len(idx), ci)); cls.append(np.full(len(idx), CLASS_TO_ID[meta.at[cid, "cls"]]))
    return {"crops": np.concatenate(crops), "clip": np.concatenate(clip_idx), "step": np.concatenate(steps),
            "cls": np.concatenate(cls), "clips": clips}


def augment(x: torch.Tensor) -> torch.Tensor:
    """배치 단위 증강: 좌우 반전, 밝기·대비, 잡음, 작은 평행이동·스케일."""
    B = x.shape[0]
    flip = torch.rand(B) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    a = 1 + 0.3 * (torch.rand(B, 1, 1, 1) - 0.5)
    b = 0.1 * (torch.rand(B, 1, 1, 1) - 0.5)
    x = (x - 0.5) * a + 0.5 + b
    x = x + 0.02 * torch.randn_like(x)
    theta = torch.zeros(B, 2, 3)
    s = 1 + 0.15 * (torch.rand(B) - 0.5) * 2
    theta[:, 0, 0] = s; theta[:, 1, 1] = s
    theta[:, :, 2] = 0.08 * (torch.rand(B, 2) - 0.5) * 2
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False).clamp(0, 1)


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255.0


def sample_batch(bank: dict, mode: str, rng: np.random.Generator, P: int = 32, K: int = 4):
    n_clips = len(bank["clips"])
    if mode == "class":
        # 클래스 균형: 클래스마다 같은 수의 크롭을 뽑는다(드론이 43%라 그냥 뽑으면 치우침)
        idx = []
        per = P * K // 4
        for c in range(4):
            pool = np.where(bank["cls"] == c)[0]
            idx.append(rng.choice(pool, per, replace=len(pool) < per))
        idx = np.concatenate(idx)
        return idx, bank["cls"][idx]
    clips = rng.choice(n_clips, min(P, n_clips), replace=False)   # 클립이 적은 quick 프로필 대응
    idx, grp = [], []
    for g, c in enumerate(clips):
        pool = np.where(bank["clip"] == c)[0]
        center = rng.choice(pool)
        near = pool[np.abs(bank["step"][pool] - bank["step"][center]) <= 10]  # ±1초
        idx.append(rng.choice(near, K, replace=len(near) < K)); grp.append(np.full(K, g))
    return np.concatenate(idx), np.concatenate(grp)


def train_embedder(m: pd.DataFrame, fold: int, mode: str, out_dir: Path, epochs: int = 6, steps: int = 150,
                   device: str = "cpu") -> Path:
    dst = out_dir / f"fold{fold}.pt"
    if dst.exists():
        return dst
    seed = stable_seed("embed", mode, fold)
    set_seed(seed)
    rng = np.random.default_rng(seed)
    train_clips = m[(m.fold != fold) & (m[f"val_of_{fold}"] == 0)].clip_id.tolist()
    bank = load_crop_bank(m, train_clips)
    net = EmbedNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps)
    hist = []
    for ep in range(epochs):
        net.train()
        losses = []
        for _ in range(steps):
            idx, grp = sample_batch(bank, mode, rng)
            x = augment(to_tensor(bank["crops"][idx])).to(device)
            loss = supcon_loss(net(x), torch.as_tensor(grp, device=device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        hist.append(float(np.mean(losses)))
        log.info(f"  [embed {mode} fold{fold}] epoch {ep + 1}/{epochs} loss {hist[-1]:.3f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), dst)
    save_json({"loss": hist, "n_train_crops": int(len(bank["crops"]))}, out_dir / f"fold{fold}_train.json")
    return dst


@torch.no_grad()
def embed_crops(net: EmbedNet, crops: np.ndarray, device: str = "cpu", bs: int = 1024) -> np.ndarray:
    net.eval()
    out = [net(to_tensor(crops[i:i + bs]).to(device)).cpu().numpy() for i in range(0, len(crops), bs)]
    return np.concatenate(out) if out else np.zeros((0, 128), np.float32)


def embed_all_gt(m: pd.DataFrame, fold: int, weights: Path, out_path: Path, device: str = "cpu") -> None:
    """fold k 임베더로 모든 클립의 GT 크롭을 임베딩(테스트 클립 포함) → 식별 모델 입력."""
    if out_path.exists():
        return
    net = EmbedNet().to(device)
    net.load_state_dict(torch.load(weights, map_location=device))
    res = {}
    for cid in m.clip_id:
        t = load_gt_track(cid)
        e = np.zeros((len(t["frames"]), 128), np.float16)
        idx = np.where(t["present"])[0]
        if len(idx):
            e[idx] = embed_crops(net, t["crops"][idx], device).astype(np.float16)
        res[cid] = e
    np.savez_compressed(out_path, **res)


def knn_probe(m: pd.DataFrame, fold: int, emb_path: Path, k: int = 10) -> dict:
    """임베딩 품질: 테스트 fold 크롭의 클래스를 학습 fold 크롭 kNN으로 맞히는 정확도(프레임 단위·균형)."""
    E = np.load(emb_path)
    meta = m.set_index("clip_id")
    def gather(clips, every):
        X, y = [], []
        for cid in clips:
            t = load_gt_track(cid)
            idx = np.where(t["present"])[0][::every]
            X.append(E[cid][idx].astype(np.float32)); y.append(np.full(len(idx), CLASS_TO_ID[meta.at[cid, "cls"]]))
        return np.concatenate(X), np.concatenate(y)
    Xtr, ytr = gather(m[m.fold != fold].clip_id, 5)
    Xte, yte = gather(m[m.fold == fold].clip_id, 5)
    sims = Xte @ Xtr.T
    nn_idx = np.argpartition(-sims, k, axis=1)[:, :k]
    pred = np.array([np.bincount(ytr[r], minlength=4).argmax() for r in nn_idx])
    bacc = float(np.mean([np.mean(pred[yte == c] == c) for c in range(4) if (yte == c).any()]))
    return {"knn_balanced_acc": bacc, "n_test": int(len(yte))}
