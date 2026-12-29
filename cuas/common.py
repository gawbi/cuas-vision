"""프로젝트 전역에서 쓰는 공통 유틸리티.

- 경로 규칙(데이터/결과 폴더), 시드 고정, JSON 입출력, 단계 완료 표시(DONE.json)
- Windows 호환을 위해 모든 경로는 pathlib 사용, 텍스트는 UTF-8로 저장
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 경로
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 데이터 폴더는 환경변수로 바꿀 수 있다(예: 외장 SSD). 한글 경로는 OpenCV가 못 읽는 경우가 있어 ASCII 경로 권장.
DATA_ROOT = Path(os.environ.get("CUAS_DATA", PROJECT_ROOT / "data"))
RAW_DIR = DATA_ROOT / "raw"            # 원본 영상·라벨
CACHE_DIR = DATA_ROOT / "cache"        # 해독된 라벨, 카메라 운동, 크롭 등 중간 산출물
YOLO_DIR = DATA_ROOT / "yolo"          # Ultralytics 학습용 프레임 데이터셋
RESULTS_ROOT = Path(os.environ.get("CUAS_RESULTS", PROJECT_ROOT / "results"))

DATASET_URL = "https://raw.githubusercontent.com/DroneDetectionThesis/Drone-detection-dataset/master/Data"
CLASSES = ["DRONE", "BIRD", "AIRPLANE", "HELICOPTER"]          # 데이터셋 클래스 순서(고정)
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
BINS = ["CLOSE", "MEDIUM", "DISTANT"]
SENSORS = ["IR", "V"]
SENSOR_SIZE = {"IR": (320, 256), "V": (640, 512)}               # (너비, 높이)
FPS = 30


def results_dir(profile: str) -> Path:
    """프로필(quick/cpu/core/extended)별 결과 폴더."""
    d = RESULTS_ROOT / profile
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 재현성
# ---------------------------------------------------------------------------
def stable_seed(*keys: Any) -> int:
    """실험 이름·fold 등으로부터 항상 같은 시드를 만든다(파이썬 hash()는 실행마다 달라서 쓰지 않음)."""
    h = hashlib.sha256("|".join(map(str, keys)).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def set_seed(seed: int, deterministic: bool = False) -> None:
    """random / numpy / torch 시드를 한 번에 고정."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device(prefer: str | None = None) -> str:
    """'cuda:0' 등 사용할 장치 문자열. prefer가 주어지면 그대로 존중."""
    if prefer not in (None, "", "auto"):
        return str(prefer) if not str(prefer).isdigit() else f"cuda:{prefer}"
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ---------------------------------------------------------------------------
# 입출력
# ---------------------------------------------------------------------------
def _to_jsonable(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, np.ndarray):
        return [_to_jsonable(x) for x in o.tolist()]
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(x) for x in o]
    if isinstance(o, Path):
        return o.as_posix()
    return o


def save_json(obj: Any, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")   # 프로세스마다 다른 임시 파일(동시 실행 시 충돌 방지)
    tmp.write_text(json.dumps(_to_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)  # 중간에 끊겨도 반쯤 쓴 파일이 남지 않게 원자적 교체


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_done(stage_dir: Path) -> bool:
    """단계가 끝났는지(DONE.json 존재) 확인 — 재실행 시 건너뛰기용."""
    return (Path(stage_dir) / "DONE.json").exists()


def mark_done(stage_dir: Path, **info: Any) -> None:
    save_json({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), **info}, Path(stage_dir) / "DONE.json")


def env_info() -> dict:
    """결과 재현을 위해 라이브러리 버전과 장치를 기록."""
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ["numpy", "torch", "ultralytics", "cv2", "sklearn"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    try:
        import torch

        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    return info


# ---------------------------------------------------------------------------
# 로깅·시간 측정
# ---------------------------------------------------------------------------
def get_logger(name: str = "cuas") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


@contextmanager
def timer(label: str, log: logging.Logger | None = None):
    t0 = time.perf_counter()
    yield
    (log or get_logger()).info(f"{label}: {time.perf_counter() - t0:.1f}s")


def imread_any(path: Path | str, flags: int | None = None):
    """한글 등 비ASCII 경로에서도 동작하는 이미지 읽기(cv2.imread 대신 imdecode)."""
    import cv2

    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR if flags is None else flags)
