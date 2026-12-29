"""데이터셋 다운로드.

Svanström et al.(2021) 다중센서 드론 탐지 데이터셋(CC0)을 GitHub에서 직접 받는다.
- 설명 엑셀 1개 + 클립별 영상(.mp4)과 라벨(_LABELS.mat) 650쌍
- 이미 받은 파일은 건너뛰므로 중간에 끊겨도 다시 실행하면 이어서 받는다.
"""
from __future__ import annotations

import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..common import DATASET_URL, RAW_DIR, get_logger

log = get_logger()
DESCRIPTION = "Video_dataset_description.xlsx"


def _fetch(url: str, dst: Path, retries: int = 4, timeout: int = 60) -> int:
    """URL 하나를 dst로 저장(임시 파일에 받은 뒤 이름 변경). 반환값: 바이트 수."""
    if dst.exists() and dst.stat().st_size > 0:
        return dst.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                data = r.read()
            tmp.write_bytes(data)
            tmp.replace(dst)
            return len(data)
        except Exception as e:  # noqa: BLE001 — 네트워크 오류는 재시도
            if attempt == retries - 1:
                raise RuntimeError(f"다운로드 실패: {url} ({e})") from e
            time.sleep(2 * (attempt + 1))
    return 0


def download_description(raw_dir: Path = RAW_DIR) -> Path:
    dst = raw_dir / DESCRIPTION
    _fetch(f"{DATASET_URL}/{DESCRIPTION}", dst)
    return dst


def download_clips(clip_ids: list[str], raw_dir: Path = RAW_DIR, workers: int = 8) -> dict:
    """clip_id(예: 'IR_DRONE_001') 목록의 영상과 라벨을 병렬로 받는다."""
    jobs = []
    for cid in clip_ids:
        sensor = cid.split("_")[0]
        sub = f"Video_{sensor}"
        for suffix in (".mp4", "_LABELS.mat"):
            name = f"{cid}{suffix}"
            jobs.append((f"{DATASET_URL}/{sub}/{name}", raw_dir / sub / name))
    total, failed = 0, []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_fetch, u, d): (u, d) for u, d in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                total += f.result()
            except Exception as e:  # noqa: BLE001
                failed.append(str(e))
            if i % 200 == 0 or i == len(jobs):
                log.info(f"  다운로드 {i}/{len(jobs)} 파일, {total / 1e6:.1f} MB")
    if failed:
        log.info(f"  실패 {len(failed)}개 — 다시 실행하면 이어 받습니다. 예: {failed[0]}")
    return {"files": len(jobs), "bytes": total, "failed": failed}
