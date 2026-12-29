"""YOLO 학습용 프레임 데이터셋 만들기.

- 연속 프레임은 거의 같은 그림이라 10프레임마다 1장만 뽑는다(30fps → 3장/초).
  CPU 프로필은 그중 30프레임마다 1장(1장/초)만 사용.
- 이미지와 라벨은 클립별 폴더에 한 번만 저장하고, fold마다 '이미지 경로 목록(txt)'만 따로 만든다.
  (Ultralytics는 경로의 /images/ 를 /labels/ 로 바꿔 라벨을 찾는다.)
- YOLO 라벨 형식: 클래스 cx cy w h (0~1 정규화). 클립 클래스 외의 객체(드론 영상 속 새 등)도 포함.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

from ..common import CACHE_DIR, CLASS_TO_ID, RAW_DIR, SENSOR_SIZE, YOLO_DIR, get_logger, load_json
from .labels import SLOT_CLASSES

log = get_logger()
EXTRACT_STRIDE = 10


def _extract_clip(args) -> int:
    row, stride = args
    cid, sensor = row["clip_id"], row["sensor"]
    W, H = SENSOR_SIZE[sensor]
    img_dir = YOLO_DIR / "images" / cid
    lab_dir = YOLO_DIR / "labels" / cid
    if (img_dir / ".done").exists():
        return len(list(img_dir.glob("*.jpg")))
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    frames = load_json(CACHE_DIR / "labels" / f"{cid}.json")["frames"]
    cap = cv2.VideoCapture(str(RAW_DIR / row["video"]))
    t, n = 0, 0
    q = 95 if sensor == "IR" else 92
    while True:
        ok = cap.grab()
        if not ok:
            break
        if t % stride == 0:
            ok, img = cap.retrieve()
            if ok:
                name = f"{cid}_f{t:05d}"
                cv2.imwrite(str(img_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, q])
                lines = []
                for x, y, w, h, slot in frames[t] if t < len(frames) else []:
                    c = CLASS_TO_ID[SLOT_CLASSES[int(slot)]]
                    lines.append(f"{c} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
                (lab_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
                n += 1
        t += 1
    cap.release()
    (img_dir / ".done").write_text(str(n))
    return n


def extract_frames(m: pd.DataFrame, stride: int = EXTRACT_STRIDE, workers: int = 2) -> int:
    rows = [(r, stride) for r in m.to_dict("records")]
    with ProcessPoolExecutor(workers) as ex:
        counts = list(ex.map(_extract_clip, rows, chunksize=8))
    log.info(f"프레임 추출 완료: {sum(counts)}장 ({len(rows)}개 클립, {stride}프레임 간격)")
    return sum(counts)


def write_fold_lists(m: pd.DataFrame, fold: int, out_dir: Path, sensors=("IR", "V"),
                     train_stride: int = 10, eval_stride: int = 30, exclude_youtube: bool = False) -> Path:
    """fold k용 train/val/test 이미지 목록과 data.yaml을 만든다. 반환: data.yaml 경로."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = m[m.sensor.isin(sensors)]
    if exclude_youtube:
        sub = sub[sub.source != "youtube"]
    parts = {
        "train": sub[(sub.fold != fold) & (sub[f"val_of_{fold}"] == 0)],
        "val": sub[(sub.fold != fold) & (sub[f"val_of_{fold}"] == 1)],
        "test": sub[sub.fold == fold],
    }
    for split, df in parts.items():
        stride = train_stride if split == "train" else eval_stride
        paths = []
        for cid in df.clip_id:
            for p in sorted((YOLO_DIR / "images" / cid).glob("*.jpg")):
                if int(p.stem.rsplit("_f", 1)[1]) % stride == 0:
                    paths.append(p.resolve().as_posix())
        (out_dir / f"{split}.txt").write_text("\n".join(paths), encoding="utf-8")
    names = {v: k for k, v in CLASS_TO_ID.items()}
    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        + "names:\n" + "".join(f"  {i}: {names[i]}\n" for i in range(len(names)))
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return out_dir / "data.yaml"
