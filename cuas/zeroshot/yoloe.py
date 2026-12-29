"""텍스트 프롬프트 제로샷 검출 기준선 (수업 15주: 멀티모달 모델).

YOLOE(Wang et al., 2025)는 MobileCLIP 텍스트 인코더로 만든 클래스 이름 임베딩과 영상 특징을 대조해
'학습에 없던 클래스'도 이름만으로 찾는 개방형 어휘(open-vocabulary) 검출기다.
여기서는 "drone", "bird", "airplane", "helicopter" 네 단어만 주고, 이 데이터로 전혀 학습하지 않은 채
같은 평가 프레임에서 mAP를 재서 '미세조정의 가치'를 보인다.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..common import CLASS_TO_ID, RAW_DIR, get_logger

log = get_logger()
PROMPTS = {"drone": "DRONE", "bird": "BIRD", "airplane": "AIRPLANE", "helicopter": "HELICOPTER"}


def load_yoloe(weights: str = "yoloe-11s-seg.pt", device: str = "cpu"):
    from ultralytics import YOLOE

    from ..det.train import resolve_weights

    import os

    from ..common import DATA_ROOT

    model = YOLOE(resolve_weights(weights))
    names = list(PROMPTS)
    # 텍스트 인코더(mobileclip_blt.ts, 약 570MB)는 현재 폴더에 내려받히므로 가중치 폴더로 잠시 이동해서 실행
    cwd = os.getcwd()
    (DATA_ROOT / "weights").mkdir(parents=True, exist_ok=True)
    os.chdir(DATA_ROOT / "weights")
    try:
        model.set_classes(names, model.get_text_pe(names))
    finally:
        os.chdir(cwd)
    return model


def zeroshot_clips(model, rows: list[dict], out_dir: Path, eval_stride: int = 30, imgsz: int = 640,
                   device: str = "cpu") -> None:
    """평가 프레임만 추론해 검출기 캐시와 같은 형식(npz)으로 저장."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [CLASS_TO_ID[PROMPTS[n]] for n in PROMPTS]
    for i, r in enumerate(rows):
        dst = out_dir / f"{r['clip_id']}.npz"
        if dst.exists():
            continue
        cap = cv2.VideoCapture(str(RAW_DIR / r["video"]))
        frames, fidx, t = [], [], 0
        while cap.grab():
            if t % eval_stride == 0:
                ok, img = cap.retrieve()
                if ok:
                    frames.append(img); fidx.append(t)
            t += 1
        cap.release()
        rows_ = {"frame": [], "xywh": [], "conf": [], "cls": [], "scores": []}
        for f, res in zip(fidx, model.predict(frames, conf=0.01, iou=0.6, imgsz=imgsz, agnostic_nms=True,
                                              device=device, verbose=False, max_det=50)):
            b = res.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy()
            cls = np.array([ids[int(c)] for c in b.cls.cpu().numpy()])
            conf = b.conf.cpu().numpy()
            sc = np.zeros((len(cls), 4), np.float32)
            sc[np.arange(len(cls)), cls] = conf
            rows_["frame"].append(np.full(len(cls), f)); rows_["cls"].append(cls); rows_["conf"].append(conf)
            rows_["xywh"].append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]]); rows_["scores"].append(sc)
        cat = {k: (np.concatenate(v) if v else np.zeros((0, 4) if k in ("xywh", "scores") else (0,))) for k, v in rows_.items()}
        np.savez_compressed(dst, n_frames=np.int32(t), stride=np.int32(eval_stride), **cat)
        if (i + 1) % 20 == 0:
            log.info(f"  제로샷 {i + 1}/{len(rows)} 클립")
