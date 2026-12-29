"""검출기 학습 (수업 2–5주: 분류·전이학습·객체 검출, 10–11주: 트랜스포머 검출기).

COCO로 사전학습된 YOLO11(CNN)·RT-DETR(트랜스포머)을 4클래스(드론·새·항공기·헬기)로 미세조정한다.
- 전이학습: 백본·넥은 COCO 가중치에서 시작, 분류 헤드만 4클래스로 새로 만든다(Ultralytics가 자동 처리).
- 작은 표적 보호: 확대·축소 증강 폭을 줄이고(scale 0.3) 회전·상하반전은 끈다(하늘/지면 방향은 의미가 있음).
- 중간에 끊겨도 last.pt에서 이어서 학습(resume).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..common import get_logger, load_json, save_json, stable_seed
from ..data.frames import write_fold_lists

log = get_logger()


def resolve_weights(name: str) -> str:
    """사전학습 가중치를 data/weights/ 에 받아 두고 그 경로를 돌려준다(GitHub release에서 자동 다운로드)."""
    from ultralytics.utils.downloads import attempt_download_asset

    from ..common import DATA_ROOT

    p = Path(name)
    if p.exists():
        return str(p)
    wdir = DATA_ROOT / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    target = wdir / p.name
    if not target.exists():
        got = Path(attempt_download_asset(p.name))
        if got.resolve() != target.resolve():
            got.replace(target)
    return str(target)


def train_detector(m: pd.DataFrame, fold: int, cfg: dict, out_root: Path, tag: str | None = None) -> Path:
    """fold 하나에 대해 검출기를 학습하고 best.pt 경로를 돌려준다.

    cfg 예: {"model": "yolo11n.pt", "imgsz": 416, "epochs": 15, "batch": 16, "train_stride": 30,
             "eval_stride": 30, "sensors": ["IR", "V"], "device": "cpu", "workers": 2}
    """
    from ultralytics import RTDETR, YOLO

    tag = tag or f"{Path(cfg['model']).stem}_{''.join(cfg.get('sensors', ['IR', 'V']))}"
    run_dir = out_root / tag / f"fold{fold}"
    best = run_dir / "weights" / "best.pt"
    if best.exists() and (run_dir / "train_done.json").exists():
        log.info(f"[det] {tag} fold{fold}: 이미 학습됨 → 건너뜀")
        return best
    data_yaml = write_fold_lists(m, fold, run_dir / "lists", sensors=tuple(cfg.get("sensors", ["IR", "V"])),
                                 train_stride=cfg["train_stride"], eval_stride=cfg["eval_stride"],
                                 exclude_youtube=cfg.get("exclude_youtube", False))
    is_detr = "rtdetr" in cfg["model"].lower()
    last = run_dir / "weights" / "last.pt"
    model_cls = RTDETR if is_detr else YOLO
    if last.exists():
        log.info(f"[det] {tag} fold{fold}: last.pt에서 이어서 학습")
        model = model_cls(str(last))
        model.train(resume=True)
    else:
        model = model_cls(resolve_weights(cfg["model"]))
        model.train(
            data=str(data_yaml), imgsz=cfg["imgsz"], epochs=cfg["epochs"], batch=cfg["batch"],
            device=cfg.get("device", "cpu"), workers=cfg.get("workers", 2),
            project=str(run_dir.parent.resolve()), name=run_dir.name, exist_ok=True,
            seed=stable_seed("det", tag, fold) % 10000, deterministic=False,
            patience=cfg.get("patience", 15), cos_lr=True, close_mosaic=cfg.get("close_mosaic", 5),
            optimizer=cfg.get("optimizer", "auto"), lr0=cfg.get("lr0", 0.01 if not is_detr else 1e-4),
            degrees=0.0, flipud=0.0, fliplr=0.5, scale=0.3, translate=0.1, mosaic=cfg.get("mosaic", 1.0),
            amp=cfg.get("amp", True), plots=True, val=True, verbose=False, cache=cfg.get("cache", False),
            fraction=cfg.get("fraction", 1.0),
        )
    save_json({"tag": tag, "fold": fold, "cfg": cfg}, run_dir / "train_done.json")
    return best
