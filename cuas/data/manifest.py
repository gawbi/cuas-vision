"""데이터셋 설명 엑셀 → 클립 목록(manifest) 만들기.

엑셀 열: SENSOR, CLASS, NUMBER, DISTANCE BIN, INTER BIN NUMBER, DRONE TYPE / INTERNET SOURCE
- 인터넷(유튜브) 출처 클립은 source='youtube'로 표시해 지름길 학습 점검에 쓴다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..common import CACHE_DIR, RAW_DIR
from .download import DESCRIPTION


def build_manifest(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = pd.read_excel(raw_dir / DESCRIPTION, engine="openpyxl")
    df.columns = [str(c).strip().upper().replace("  ", " ") for c in df.columns]
    col = {c: c for c in df.columns}
    src_col = next(c for c in df.columns if c.startswith("DRONE TYPE"))
    bin_col = next(c for c in df.columns if c.startswith("DISTANCE"))
    inter_col = next(c for c in df.columns if c.startswith("INTER BIN"))
    out = pd.DataFrame(
        {
            "sensor": df[col["SENSOR"]].astype(str).str.strip(),
            "cls": df[col["CLASS"]].astype(str).str.strip(),
            "number": df[col["NUMBER"]].astype(int),
            "bin": df[bin_col].astype(str).str.strip(),
            "inter_bin": df[inter_col].astype(int),
            "meta": df[src_col].fillna("").astype(str).str.strip(),
        }
    )
    out["source"] = ["youtube" if m.startswith("http") else "own" for m in out["meta"]]
    out["drone_type"] = [m if (s == "own" and m) else "" for m, s in zip(out["meta"], out["source"])]
    out["clip_id"] = [f"{s}_{c}_{n:03d}" for s, c, n in zip(out["sensor"], out["cls"], out["number"])]
    out["video"] = [f"Video_{s}/{cid}.mp4" for s, cid in zip(out["sensor"], out["clip_id"])]
    out["label"] = [f"Video_{s}/{cid}_LABELS.mat" for s, cid in zip(out["sensor"], out["clip_id"])]
    out = out.drop(columns=["meta"]).sort_values(["sensor", "cls", "number"]).reset_index(drop=True)
    return out


def load_manifest() -> pd.DataFrame:
    """캐시된 manifest(라벨·감사 정보가 붙은 최종본)를 읽는다."""
    return pd.read_csv(CACHE_DIR / "manifest.csv", keep_default_na=False)
