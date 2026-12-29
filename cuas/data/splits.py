"""데이터 분할(5-fold) — 정보 누수를 막는 '시간순 묶음' 분할.

[문제] 클립 번호는 녹화 순서다. 한 번의 비행(예: 헬기 통과)이 10초짜리 클립 여러 개로 잘려 있어,
       클립 단위로 무작위 분할하면 '학습한 비행의 바로 다음 10초'로 평가하게 된다(낙관적 편향).
[해결] (센서, 클래스)별로 번호순 정렬 후 16개 묶음(chunk)으로 자르고, (클래스, 묶음)을 그룹으로 삼아
       StratifiedGroupKFold로 나눈다. 같은 그룹은 반드시 같은 fold에 들어간다.
       열화상·가시광은 같은 녹화 세션 순서를 따르므로 같은 묶음 번호를 공유시켜 세션 누수도 줄인다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold

N_CHUNKS = 16
N_FOLDS = 5


def add_chunks(m: pd.DataFrame, n_chunks: int = N_CHUNKS) -> pd.DataFrame:
    m = m.copy()
    m["chunk"] = -1
    for (_, _), idx in m.groupby(["sensor", "cls"]).groups.items():
        sub = m.loc[idx].sort_values("number")
        rank = np.arange(len(sub))
        m.loc[sub.index, "chunk"] = (n_chunks * rank // len(sub)).astype(int)
    m["group"] = m["cls"] + "_" + m["chunk"].astype(str)
    return m


def make_folds(m: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = 0, val_frac: float = 0.12) -> pd.DataFrame:
    """fold 열(0..4)과, 각 fold의 학습 데이터 안에서 쓸 내부 검증용 플래그 val_of_<k>를 붙인다."""
    m = add_chunks(m)
    y = (m["sensor"] + "_" + m["cls"] + "_" + m["bin"]).values
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    m["fold"] = -1
    for k, (_, te) in enumerate(sgkf.split(m, y, groups=m["group"].values)):
        m.loc[m.index[te], "fold"] = k
    rng = np.random.default_rng(seed)
    for k in range(n_folds):
        col = f"val_of_{k}"
        m[col] = 0
        train = m[m.fold != k]
        # 내부 검증: 학습 fold의 그룹 중 클래스별로 약 12%를 떼어 조기 종료·임계값 결정에 쓴다(테스트는 절대 안 봄)
        for cls, sub in train.groupby("cls"):
            groups = sorted(sub["group"].unique())
            n_val = max(1, int(round(val_frac * len(groups))))
            pick = set(rng.choice(groups, n_val, replace=False))
            m.loc[sub.index[sub["group"].isin(pick)], col] = 1
    return m


def random_folds(m: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = 0) -> pd.Series:
    """누수 대조 실험용: 그룹을 무시한 클립 단위 무작위 분할."""
    out = pd.Series(-1, index=m.index)
    for k, (_, te) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(m)):
        out.iloc[te] = k
    return out


def random_split_manifest(m: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = 0, val_frac: float = 0.12) -> pd.DataFrame:
    """'흔한 방식' 대조군: 연속 클립 묶음을 무시하고 클립 단위로 층화 무작위 5-fold + 내부 검증도 클립 단위 무작위.
    같은 모델을 이 분할과 본 분할(시간순 묶음)로 각각 학습·평가해 점수 차이 = 누수로 부풀려진 정도를 잰다."""
    from sklearn.model_selection import StratifiedKFold

    r = m.copy()
    y = (r["sensor"] + "_" + r["cls"] + "_" + r["bin"]).values
    if pd.Series(y).value_counts().min() < n_folds:   # 작은 부분집합(quick)에서는 거리 구간을 빼고 층화
        y = (r["sensor"] + "_" + r["cls"]).values
    r["fold"] = -1
    if pd.Series(y).value_counts().min() < n_folds:
        splits = KFold(n_folds, shuffle=True, random_state=seed).split(r)
    else:
        splits = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(r, y)
    for k, (_, te) in enumerate(splits):
        r.loc[r.index[te], "fold"] = k
    rng = np.random.default_rng(seed + 1)
    for k in range(n_folds):
        col = f"val_of_{k}"
        r[col] = 0
        for _, sub in r[r.fold != k].groupby("cls"):
            n_val = max(1, int(round(val_frac * len(sub))))
            r.loc[rng.choice(sub.index, n_val, replace=False), col] = 1
    return r


def neighbor_leak(m: pd.DataFrame) -> dict:
    """테스트 클립의 '바로 앞·뒤 번호 클립'(같은 센서·클래스 = 같은 비행일 가능성)이 학습 쪽에 있는 비율."""
    key = {(s, c, int(n)): f for s, c, n, f in zip(m.sensor, m.cls, m.number, m.fold)}
    hit = tot = 0
    for s, c, n, f in zip(m.sensor, m.cls, m.number, m.fold):
        nb = [key.get((s, c, int(n) + d)) for d in (-1, 1)]
        nb = [x for x in nb if x is not None]
        if nb:
            tot += 1
            hit += any(x != f for x in nb)
    return {"frac_test_clips_with_neighbor_in_train": hit / max(tot, 1), "n": tot}


def check_no_leak(m: pd.DataFrame) -> None:
    """같은 그룹이 두 fold에 걸치지 않는지, 내부 검증이 테스트 fold와 겹치지 않는지 확인."""
    per_group = m.groupby("group")["fold"].nunique()
    bad = per_group[per_group > 1]
    assert bad.empty, f"그룹이 여러 fold에 걸침: {bad.index.tolist()[:5]}"
    for k in sorted(m.fold.unique()):
        assert not ((m.fold == k) & (m[f"val_of_{k}"] == 1)).any(), "검증 세트가 테스트 fold와 겹침"
