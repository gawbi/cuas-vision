"""궤적 예측 모델 학습·평가(5-fold).

- 입력·출력은 학습 세트 미래 변위의 표준편차(scale)로 나눠 단위 분산에 가깝게 맞춘다(확산·흐름 학습 안정).
- 결정론적 모델과 칼만은 검증 잔차로 스텝별 σ를 맞춘 가우시안에서 표본을 뽑아 확률 지표를 계산한다.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..common import CLASSES, get_logger, save_json, set_seed, stable_seed
from .baselines import ca_fit, cv_last, kalman_cv, tune_kalman
from .data import make_windows
from .metrics import sample_metrics, summarize
from .models import FORECASTERS

log = get_logger()
K = 20


def _scale_past(past: np.ndarray, s: float) -> np.ndarray:
    p = past.copy()
    p[..., :4] /= s       # 상대 위치·속도만 스케일(크기·센서 특징은 그대로)
    return p


def train_forecaster(name: str, tr: dict, s: float, cfg: dict, seed: int, device: str = "cpu"):
    set_seed(seed)
    model = FORECASTERS[name]().to(device)
    X = torch.from_numpy(_scale_past(tr["past"], s)).to(device)
    Y = torch.from_numpy(tr["future"] / s).to(device)
    bs = cfg.get("batch", 256)
    steps_per_ep = max(1, len(X) // bs)
    total = cfg.get("epochs", 40) * steps_per_ep
    if name == "gan":
        g_params = list(model.enc.parameters()) + list(model.gen.parameters())
        opt = torch.optim.Adam(g_params, lr=1e-3, betas=(0.5, 0.99))
        opt_d = torch.optim.Adam(model.disc.parameters(), lr=1e-3, betas=(0.5, 0.99))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        opt_d = None
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total, pct_start=0.1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for step in range(total):
        idx = torch.randint(0, len(X), (bs,), generator=g)
        xb, yb = X[idx], Y[idx]
        if opt_d is not None:            # GAN: 판별기 한 번 → 생성기 한 번 번갈아 갱신
            ld = model.d_loss(xb, yb)
            opt_d.zero_grad(); ld.backward(); opt_d.step()
        loss = model.loss(xb, yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    model.eval()
    return model


@torch.no_grad()
def model_samples(model, past: np.ndarray, s: float, k: int = K, device: str = "cpu", **kw) -> np.ndarray:
    X = torch.from_numpy(_scale_past(past, s)).to(device)
    out = []
    for i in range(0, len(X), 512):
        smp = model.sample(X[i:i + 512], k, **kw) if kw else model.sample(X[i:i + 512], k)
        out.append(smp.cpu().numpy())
    return np.concatenate(out) * s


def gaussian_samples(mean: np.ndarray, sigma: np.ndarray, rng: np.random.Generator, k: int = K) -> np.ndarray:
    """mean (N,PRED,2), sigma (PRED,) → 등방 가우시안 표본 (N,k,PRED,2)."""
    noise = rng.normal(size=(mean.shape[0], k) + mean.shape[1:])
    return mean[:, None] + noise * sigma[None, None, :, None]


def residual_sigma(pred_val: np.ndarray, fut_val: np.ndarray) -> np.ndarray:
    return np.sqrt(((pred_val - fut_val) ** 2).mean((0, 2))) + 1e-3


def breakdown(per: dict, te: dict) -> dict:
    res = {"all": summarize(per)}
    for c in range(len(CLASSES)):
        res[f"cls={CLASSES[c]}"] = summarize(per, te["cls"] == c)
    for s in ("IR", "V"):
        res[f"sensor={s}"] = summarize(per, te["sensor"] == s)
    res["static_camera"] = summarize(per, te["moving"] == 0)
    res["moving_camera"] = summarize(per, te["moving"] == 1)
    return res


def run_fold(m: pd.DataFrame, fold: int, out_root: Path, cfg: dict, models: list[str] | None = None,
             device: str = "cpu", compensate: bool = True, tag: str = "main") -> dict:
    d = out_root / tag / f"fold{fold}"
    if (d / "metrics.json").exists():
        return {}
    ids = {k: m[sel].clip_id.tolist() for k, sel in {
        "train": (m.fold != fold) & (m[f"val_of_{fold}"] == 0),
        "val": (m.fold != fold) & (m[f"val_of_{fold}"] == 1),
        "test": m.fold == fold}.items()}
    tr, va, te = (make_windows(m, ids[k], compensate) for k in ("train", "val", "test"))
    s = float(tr["future"].std()) + 1e-6
    rng = np.random.default_rng(stable_seed("forecast", fold))
    results, samples_store, timing = {}, {}, {}
    # --- 학습 없는 기준선 ---
    q, r = tune_kalman(va["past"], va["future"])
    for name, fn in {"cv_last": cv_last, "ca": ca_fit, "kalman": lambda p: kalman_cv(p, q, r)}.items():
        t0 = time.perf_counter()
        pv, pt = fn(va["past"]), fn(te["past"])
        timing[name] = (time.perf_counter() - t0) / max(1, len(te["past"]) + len(va["past"])) * 1e3
        smp = gaussian_samples(pt, residual_sigma(pv, va["future"]), rng)
        results[name] = breakdown(sample_metrics(smp, te["future"]), te)
        samples_store[name] = smp[:, :8].astype(np.float16)
    # --- 학습 모델 ---
    for name in models or list(FORECASTERS):
        model = train_forecaster(name, tr, s, cfg, stable_seed("forecast", name, fold), device)
        if name == "det":
            pv = model_samples(model, va["past"], s, 1, device)[:, 0]
            t0 = time.perf_counter()
            pt = model_samples(model, te["past"], s, 1, device)[:, 0]
            timing[name] = (time.perf_counter() - t0) / max(1, len(te["past"])) * 1e3
            smp = gaussian_samples(pt, residual_sigma(pv, va["future"]), rng)
            results[name] = breakdown(sample_metrics(smp, te["future"]), te)
            samples_store[name] = smp[:, :8].astype(np.float16)
            d.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), d.parent / f"det_fold{fold}.pt")   # 짐벌 시뮬레이션에서 재사용
            continue
        variants = {name: {}}
        if name == "flow":
            variants = {"flow_1step": {"steps": 1}, "flow_10step": {"steps": 10}}
        for vname, kw in variants.items():
            t0 = time.perf_counter()
            smp = model_samples(model, te["past"], s, K, device, **kw)
            timing[vname] = (time.perf_counter() - t0) / max(1, len(te["past"])) * 1e3
            results[vname] = breakdown(sample_metrics(smp, te["future"]), te)
            samples_store[vname] = smp[:, :8].astype(np.float16)
        if name == "flow":
            torch.save(model.state_dict(), d.parent / f"flow_fold{fold}.pt")
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "test_samples.npz", future=te["future"].astype(np.float16), clip=te["clip"],
                        t0=te["t0"], **{f"s_{k}": v for k, v in samples_store.items()})
    out = {"fold": fold, "scale": s, "kalman_qr": [q, r], "n": {k: int(len(v["past"])) for k, v in
                                                                  zip(("train", "val", "test"), (tr, va, te))},
           "ms_per_window": timing, "results": results}
    save_json(out, d / "metrics.json")
    a = {k: v["all"] for k, v in results.items()}
    log.info(f"  [forecast {tag} fold{fold}] ADE " + " ".join(f"{k}={v['ade']:.2f}" for k, v in a.items()))
    return out
