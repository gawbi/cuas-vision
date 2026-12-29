"""결과 압축 — 실험이 끝나면 `python pack_results.py --profile core` → results_core.zip 을 보내 주세요.

큰 파일(중간 가중치, 임베딩 배열, 학습용 이미지 목록)은 빼고, 논문·데모에 필요한 것만 담는다.
fold 0의 최종 모델들은 데모 영상 렌더링용으로 포함한다.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

KEEP_WEIGHTS = ("fold0/weights/best.pt",)


def keep(p: Path, rel: str) -> bool:
    if rel.endswith(".pt"):
        if any(rel.endswith(k) for k in KEEP_WEIGHTS) and "/det/" in f"/{rel}":
            return True
        if "/foundation/" in f"/{rel}" and p.stat().st_size < 20 * 2**20:
            return True   # LoRA 어댑터+투영 머리(학습한 가중치만, 수 MB) — 모델 공개·재현용
        # 데모에 쓰는 fold 0 모델(식별·임베딩·예측)
        return ("fold0" in rel and ("/temporal/main/transformer/" in f"/{rel}" or "/embed/class/" in f"/{rel}")) or \
            rel.endswith(("flow_fold0.pt", "det_fold0.pt"))
    if "/lists/" in f"/{rel}" or rel.endswith((".part", ".tmp")):
        return False
    if p.name.startswith("emb_fold") and p.suffix == ".npz":
        return False
    return p.stat().st_size < 200 * 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="core")
    a = ap.parse_args()
    root = Path(__file__).resolve().parent / "results" / a.profile
    dst = Path(__file__).resolve().parent / f"results_{a.profile}.zip"
    n, size = 0, 0
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if keep(p, rel):
                    z.write(p, f"{a.profile}/{rel}")
                    n += 1; size += p.stat().st_size
    print(f"{dst.name}: 파일 {n}개, 원본 {size / 2**20:.0f} MB → 압축 {dst.stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
