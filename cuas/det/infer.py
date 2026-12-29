"""학습된 검출기로 클립 전체를 추론해 프레임별 검출 결과를 캐시한다.

- 클래스 무관(agnostic) NMS로 '물체 하나 = 박스 하나'를 유지하고, 박스마다 4클래스 점수 벡터를 함께 저장
  (Ultralytics 기본 출력은 최고 점수 클래스 하나만 남기므로 NMS 직전 원시 출력에서 직접 뽑는다).
- 저장 형식(클립별 npz): frame(K,), xywh(K,4) 원본 픽셀, conf(K,), cls(K,), scores(K,4)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from ..common import RAW_DIR, get_logger

log = get_logger()


class Detector:
    """YOLO(NMS 필요)와 RT-DETR(end-to-end) 모두를 같은 인터페이스로 감싼 추론기."""

    def __init__(self, weights: str | Path, imgsz: int = 640, device: str = "cpu", conf: float = 0.01,
                 iou: float = 0.6, max_det: int = 50):
        from ultralytics import RTDETR, YOLO
        from ultralytics.data.augment import LetterBox

        self.is_detr = "rtdetr" in Path(weights).as_posix().lower()
        wrapper = (RTDETR if self.is_detr else YOLO)(str(weights))
        self.model = wrapper.model.to(device).eval()
        self.device, self.imgsz, self.conf, self.iou, self.max_det = device, imgsz, conf, iou, max_det
        self.nc = len(wrapper.names)
        stride = int(max(self.model.stride)) if hasattr(self.model, "stride") else 32
        self.letterbox = LetterBox((imgsz, imgsz), auto=False, stride=stride)
        self.half = device.startswith("cuda")
        if self.half:
            self.model.half()

    @torch.no_grad()
    def __call__(self, frames: list[np.ndarray]) -> list[dict]:
        from ultralytics.utils import nms, ops

        imgs = np.stack([self.letterbox(image=f) for f in frames])[..., ::-1].transpose(0, 3, 1, 2)
        x = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.device)
        x = (x.half() if self.half else x.float()) / 255.0
        preds = self.model(x)
        out = []
        if self.is_detr:
            # RT-DETR: 두 번째 출력의 디코더 마지막 층 (B,300,4) 정규화 cxcywh 박스와 (B,300,nc) 클래스 로짓을 쓴다
            # (첫 번째 출력은 이미 클래스 하나로 줄인 (B,300,6)이라 4클래스 점수 벡터가 없다)
            dec_boxes, dec_logits = preds[1][0], preds[1][1]
            dec_boxes = dec_boxes[-1] if dec_boxes.dim() == 4 else dec_boxes
            dec_scores = (dec_logits[-1] if dec_logits.dim() == 4 else dec_logits).sigmoid()
            for b, f in enumerate(frames):
                boxes, scores = dec_boxes[b], dec_scores[b].float()
                conf, cls = scores.max(-1)
                keep = conf > self.conf
                if keep.sum() > self.max_det:   # YOLO와 같게 상위 max_det개만
                    thr = conf.topk(self.max_det).values[-1]
                    keep = keep & (conf >= thr)
                xyxy = ops.xywh2xyxy(boxes[keep].float()) * self.imgsz
                xyxy = ops.scale_boxes(x.shape[2:], xyxy, f.shape[:2])
                out.append(self._pack(xyxy, conf[keep], cls[keep], scores[keep]))
            return out
        raw = preds[0] if isinstance(preds, (list, tuple)) else preds  # (B, 4+nc, N)
        dets, idxs = nms.non_max_suppression(raw, self.conf, self.iou, agnostic=True, max_det=self.max_det,
                                             return_idxs=True)
        for b, f in enumerate(frames):
            d = dets[b]
            scores = raw[b, 4:, idxs[b]].T.float() if len(d) else torch.zeros((0, self.nc))
            xyxy = ops.scale_boxes(x.shape[2:], d[:, :4].float(), f.shape[:2])
            out.append(self._pack(xyxy, d[:, 4], d[:, 5], scores))
        return out

    @staticmethod
    def _pack(xyxy, conf, cls, scores) -> dict:
        xyxy = xyxy.cpu().numpy().astype(np.float32)
        xywh = np.concatenate([xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]], 1) if len(xyxy) else np.zeros((0, 4), np.float32)
        return {"xywh": xywh, "conf": conf.float().cpu().numpy(), "cls": cls.long().cpu().numpy(),
                "scores": scores.float().cpu().numpy()}


def infer_clip(det: Detector, video_path: Path, stride: int = 1, batch: int = 16) -> dict:
    """클립 하나를 stride 간격으로 추론. 반환: npz로 저장할 평탄화 배열 사전."""
    cap = cv2.VideoCapture(str(video_path))
    frames, fidx, rows = [], [], {"frame": [], "xywh": [], "conf": [], "cls": [], "scores": []}
    t = 0

    def flush():
        for fi, r in zip(fidx, det(frames)):
            n = len(r["conf"])
            rows["frame"].append(np.full(n, fi, np.int32))
            for k in ("xywh", "conf", "cls", "scores"):
                rows[k].append(r[k])
        frames.clear()
        fidx.clear()

    while cap.grab():
        if t % stride == 0:
            ok, img = cap.retrieve()
            if ok:
                frames.append(img)
                fidx.append(t)
                if len(frames) == batch:
                    flush()
        t += 1
    if frames:
        flush()
    cap.release()
    cat = {k: (np.concatenate(v) if v else np.zeros((0,) if k in ("frame", "conf", "cls") else (0, 4))) for k, v in rows.items()}
    cat["n_frames"] = np.int32(t)
    cat["stride"] = np.int32(stride)
    return cat


def infer_clips(weights: Path, clip_rows: list[dict], out_dir: Path, imgsz: int, device: str, stride: int = 1,
                batch: int = 16) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    det = None
    for i, r in enumerate(clip_rows):
        dst = out_dir / f"{r['clip_id']}.npz"
        if dst.exists():
            continue
        det = det or Detector(weights, imgsz=imgsz, device=device)
        res = infer_clip(det, RAW_DIR / r["video"], stride=stride, batch=batch)
        np.savez_compressed(dst, **res)
        if (i + 1) % 20 == 0:
            log.info(f"  추론 {i + 1}/{len(clip_rows)} 클립")
