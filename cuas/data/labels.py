"""MATLAB groundTruth(.mat) 라벨 해독.

[문제] 공개 디코더(mcos-decoder)의 load_groundtruth()는 '한 프레임 = 박스 1개(80바이트 셀)'만 읽고,
       박스 2개 이상인 셀(112바이트 등)은 '표적 없음'으로, 진짜 빈 셀은 아예 건너뛴다.
       그 결과 새 떼·드론 2대 클립 등 50여 개 클립에서 박스가 사라지거나 프레임이 밀린다.
[해결] MAT5 요소 트리를 직접 걸어서 라벨 표 전체를 복원한다.
       - 라벨 표는 '프레임 우선' 순서로, 프레임마다 라벨 정의 4개(AIRPLANE, BIRD, DRONE, HELICOPTER) 칸을 가진다.
       - 각 칸은 N×4 double 행렬(열 우선 저장: x들, y들, w들, h들). N=0이면 그 클래스 표적 없음.
       - 예) 드론 클립 안에 새가 함께 라벨된 프레임도 정확히 복원된다.
MAT5 바이너리 걷기는 MIT 라이선스 mcos-decoder의 MatStream을 그대로 쓴다.
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np
import scipy.io
from mcos_decoder.stream import MatStream

# 라벨 정의(칸) 순서 — 전체 650개 클립에서 '클립 클래스 = 칸 위치'로 검증함(감사 단계 참고)
SLOT_CLASSES = ["AIRPLANE", "BIRD", "DRONE", "HELICOPTER"]
MX_DOUBLE_CLASS = 6
FRAME_DEPTH = 5  # 프레임 칸이 놓인 MAT5 중첩 깊이(MATLAB R2020a 저장 형식)


def _double_cells(buf: bytes) -> list[tuple[tuple[int, ...], np.ndarray]]:
    """깊이 5의 double 행렬들을 부모 그룹별로 모은 뒤, 가장 큰 그룹(= 라벨 표)을 순서대로 돌려준다."""
    groups: dict[tuple, list] = collections.defaultdict(list)

    def walk(e, depth: int, path: tuple):
        if e.type_id == 14 and depth == FRAME_DEPTH and e.children and e.children[0].type_id == 6:
            flags = e.children[0].as_array()
            if (int(flags[0]) & 0xFF) == MX_DOUBLE_CLASS:
                dims = tuple(int(v) for v in e.children[1].as_array().tolist())
                data = [c for c in e.children if c.type_id == 9]  # miDOUBLE 실수부
                arr = data[0].as_array() if data else np.zeros(0)
                groups[path[:-1]].append((dims, arr))
        for i, c in enumerate(e.children):
            walk(c, depth + 1, path + (i,))

    for ti, top in enumerate(MatStream(buf, skip_header=8).walk()):
        walk(top, 0, (ti,))
    if not groups:
        raise ValueError("라벨 표를 찾지 못함")
    return max(groups.values(), key=len)


def decode_label_file(mat_path: Path | str, img_w: int, img_h: int) -> dict:
    """라벨 파일 하나 → 프레임별 객체 목록.

    반환: {"n_label_frames": F, "frames": [[[x, y, w, h, slot], ...], ...]}
    좌표는 0부터 시작하는 연속 픽셀 좌표(왼쪽 위 모서리 기준)로 바꾸고 영상 안으로 자른다.
    MATLAB은 픽셀 중심을 (1,1)로 두므로 왼쪽 위 모서리는 x-0.5, y-0.5 가 된다.
    """
    raw = scipy.io.loadmat(str(mat_path))
    fw = raw.get("__function_workspace__")
    if fw is None:
        raise ValueError(f"{mat_path}: MCOS 객체가 아님")
    cells = _double_cells(fw.tobytes())
    n_slots = len(SLOT_CLASSES)
    n_frames = -(-len(cells) // n_slots)  # 올림 — 마지막 프레임 칸이 덜 저장된 파일(1개) 대응
    frames: list[list[list[float]]] = []
    for f in range(n_frames):
        objs = []
        for s in range(n_slots):
            k = f * n_slots + s
            if k >= len(cells):
                continue
            dims, arr = cells[k]
            if len(dims) != 2 or dims[0] == 0 or dims[1] != 4 or arr.size != dims[0] * 4:
                continue
            boxes = arr.reshape(4, dims[0]).T  # 열 우선 저장 → (N, 4)
            for x, y, w, h in boxes:
                x0, y0 = max(0.0, x - 0.5), max(0.0, y - 0.5)
                x1, y1 = min(float(img_w), x - 0.5 + w), min(float(img_h), y - 0.5 + h)
                if x1 - x0 >= 1 and y1 - y0 >= 1:
                    objs.append([round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2), s])
        frames.append(objs)
    return {"n_label_frames": n_frames, "frames": frames}


def primary_track(frames: list, cls_name: str) -> list:
    """클립 클래스의 '주 표적' 박스를 프레임마다 하나 고른다(여러 개면 직전 프레임과 가장 가까운 것).

    식별·예측 실험은 단일 표적 궤적을 쓰므로 이 함수로 궤적을 만든다. 없으면 None.
    """
    slot = SLOT_CLASSES.index(cls_name)
    out, prev = [], None
    for objs in frames:
        cand = [o[:4] for o in objs if o[4] == slot]
        if not cand:
            out.append(None)
            continue
        if prev is None or len(cand) == 1:
            pick = max(cand, key=lambda b: b[2] * b[3]) if prev is None else cand[0]
        else:
            px, py = prev[0] + prev[2] / 2, prev[1] + prev[3] / 2
            pick = min(cand, key=lambda b: (b[0] + b[2] / 2 - px) ** 2 + (b[1] + b[3] / 2 - py) ** 2)
        out.append(pick)
        prev = pick
    return out
