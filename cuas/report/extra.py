"""추가 집계 — 논문화에 필요한 통계적 근거와 새 실험(시드 반복, 부트스트랩, 부분집합, 분할 방식 대조, 로봇개).

- 시드 반복: fold{k}_r{r} 결과로 '시드에 따른 흔들림'을 따로 보고(본 표의 ±는 fold 간 표준편차)
- 부트스트랩: 5개 테스트 fold의 클립을 모두 모은(OOF) 뒤 클립을 복원추출 2000번 → 95% 신뢰구간,
  두 모델의 차이는 같은 표본으로 계산(짝지은 부트스트랩) → p값
- 부분집합: 카메라 고정/이동(지름길 점검), 인접 번호 클립이 학습에 있는지(남은 누수 점검)
- 분할 방식 대조: 무작위 분할로 다시 학습한 결과 − 본 분할 결과 = 누수로 부풀려진 정도
- 로봇개: 흔들림 수준 × 보정 방법
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

from ..common import CLASS_TO_ID, load_json
from ..temporal.train import HORIZONS, probs_at
from . import style

DRONE = CLASS_TO_ID["DRONE"]
FOLD_DIR = re.compile(r"fold(\d+)(?:_r(\d+))?$")


def _ms(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (None, None, 0)


# ---------------------------------------------------------------------------
# OOF 확률 모으기
# ---------------------------------------------------------------------------
def oof_probs(root: Path, var: str, model: str, n: int | None, rep: int = 0) -> dict:
    """clip → 확률(4). n=None이면 트랙 전체(마지막 시점), vote 모델은 프레임 확률의 누적 평균."""
    base = "frame" if model == "vote" else model
    out = {}
    for d in sorted(glob.glob(str(root / var / base / "fold*"))):
        mt = FOLD_DIR.search(Path(d).name)
        if not mt or int(mt.group(2) or 0) != rep or not Path(d, "test_logits.npz").exists():
            continue
        meta = load_json(Path(d) / "metrics.json")
        temp = 1.0 if model == "vote" else meta["eval"]["temperature"]
        z = np.load(Path(d) / "test_logits.npz")
        for cid in z.files:
            l = z[cid]
            if n is None:
                p = torch.softmax(torch.from_numpy(l) / temp, -1).numpy()
                out[cid] = p.mean(0) if model == "vote" else p[-1]
            else:
                out[cid] = probs_at([l], temp, n, vote=(model == "vote"))[0]
    return out


def _metrics(P: np.ndarray, y: np.ndarray, f1: bool = True) -> dict:
    pred = P.argmax(1)
    bacc = float(np.mean([np.mean(pred[y == c] == c) for c in range(4) if (y == c).any()]))
    isd = (y == DRONE).astype(int)
    auc = float(roc_auc_score(isd, P[:, DRONE])) if 0 < isd.sum() < len(isd) else None
    out = {"balanced_acc": bacc, "drone_auroc": auc, "n": int(len(y))}
    if f1:
        out["macro_f1"] = float(f1_score(y, pred, average="macro", labels=list(range(4))))
    return out


def bootstrap(root: Path, m: pd.DataFrame, pairs: list[tuple[str, str]], horizons=(10, 30, None), n_boot: int = 2000,
              seed: int = 0) -> dict:
    """모델별 95% CI와 짝지은 차이(a − b)의 CI·p값. pairs: [(a, b), ...] (main 변형)."""
    ycls = m.set_index("clip_id")["cls"].map(CLASS_TO_ID)
    rng = np.random.default_rng(seed)
    res = {}
    models = sorted({x for p in pairs for x in p})
    for n in horizons:
        key = "full" if n is None else str(n)
        probs = {mo: oof_probs(root, "main", mo, n) for mo in models}
        common = sorted(set.intersection(*[set(v) for v in probs.values()])) if probs else []
        if len(common) < 20:
            continue
        y = ycls.loc[common].values
        idx = rng.integers(0, len(common), (n_boot, len(common)))
        stats = {}
        for mo in models:
            P = np.stack([probs[mo][c] for c in common])
            point = _metrics(P, y)
            boots = {k: [] for k in ("balanced_acc", "drone_auroc")}
            for b in idx:
                mb = _metrics(P[b], y[b], f1=False)
                for k in boots:
                    boots[k].append(mb[k])
            stats[mo] = {k: {"point": point[k], "lo": float(np.nanpercentile(np.array(v, float), 2.5)),
                             "hi": float(np.nanpercentile(np.array(v, float), 97.5)), "boot": np.array(v, float)}
                         for k, v in boots.items()}
        diffs = {}
        for a, b in pairs:
            for k in ("balanced_acc", "drone_auroc"):
                d = stats[a][k]["boot"] - stats[b][k]["boot"]
                d = d[np.isfinite(d)]
                pt = stats[a][k]["point"] - stats[b][k]["point"]
                p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))) if len(d) else None
                diffs[f"{a}-{b}:{k}"] = {"diff": pt, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "p": p}
        for mo in stats:
            for k in stats[mo]:
                stats[mo][k].pop("boot")
        res[key] = {"n_clips": len(common), "models": stats, "diffs": diffs}
    return res


def replicate_summary(root: Path) -> dict:
    """시드 반복(fold{k}_r{r})이 있으면: 모델별 (fold×시드) 평균, 시드 간 표준편차의 fold 평균."""
    out = {}
    for model in ("frame", "meanpool", "gru", "transformer"):
        by_fold: dict[int, list] = {}
        for f in glob.glob(str(root / "main" / model / "fold*" / "metrics.json")):
            mt = FOLD_DIR.search(Path(f).parent.name)
            if mt:
                by_fold.setdefault(int(mt.group(1)), []).append(load_json(f)["eval"]["full_track"]["balanced_acc"])
        if not by_fold or max(len(v) for v in by_fold.values()) < 2:
            continue
        allv = [x for v in by_fold.values() for x in v]
        out[model] = {"mean": float(np.mean(allv)), "seed_sd": float(np.mean([np.std(v) for v in by_fold.values() if len(v) > 1])),
                      "fold_sd": float(np.std([np.mean(v) for v in by_fold.values()])),
                      "n_seeds": int(max(len(v) for v in by_fold.values())), "n_folds": len(by_fold)}
    return out


def neighbor_flags(m: pd.DataFrame) -> pd.Series:
    """테스트 클립마다: 바로 앞·뒤 번호 클립(같은 센서·클래스)이 다른 fold(=학습 쪽)에 있으면 True."""
    key = {(s, c, int(n)): f for s, c, n, f in zip(m.sensor, m.cls, m.number, m.fold)}
    flags = {}
    for cid, s, c, n, f in zip(m.clip_id, m.sensor, m.cls, m.number, m.fold):
        nb = [key.get((s, c, int(n) + d)) for d in (-1, 1)]
        flags[cid] = any(x is not None and x != f for x in nb)
    return pd.Series(flags)


def subset_analysis(root: Path, m: pd.DataFrame) -> dict:
    """카메라 고정/이동 · 인접 클립 누수 여부에 따른 성능(트랙 전체, OOF 합산)."""
    meta = m.set_index("clip_id")
    nb = neighbor_flags(m)
    res = {}
    for var, model in (("main", "transformer"), ("main", "vote"), ("main", "gru"), ("main", "meanpool"),
                       ("motion", "transformer"), ("motion_raw", "transformer"), ("appearance", "transformer")):
        pr = oof_probs(root, var, model, None)
        if len(pr) < 20:
            continue
        clips = sorted(pr)
        P = np.stack([pr[c] for c in clips])
        y = meta.loc[clips, "cls"].map(CLASS_TO_ID).values
        mov = meta.loc[clips, "camera_moving"].values.astype(int)
        nbf = nb.loc[clips].values
        d = {"all": _metrics(P, y)}
        for name, sel in (("camera_static", mov == 0), ("camera_moving", mov == 1),
                          ("neighbor_in_train", nbf), ("isolated", ~nbf)):
            if sel.sum() >= 10:
                d[name] = _metrics(P[sel], y[sel])
        res[f"{var}/{model}"] = d
    return res


# ---------------------------------------------------------------------------
# 분할 방식 대조
# ---------------------------------------------------------------------------
def protocol_summary(out: Path, temporal_summary: dict) -> dict:
    pdir = out / "protocol"
    if not pdir.exists():
        return {}
    res = {"leak": load_json(pdir / "leak.json") if (pdir / "leak.json").exists() else {}}
    for model in ("frame", "vote", "meanpool", "gru", "transformer"):
        base = "frame" if model == "vote" else model
        runs = [load_json(f) for f in sorted(glob.glob(str(pdir / "temporal" / "main" / base / "fold*" / "metrics.json")))
                if FOLD_DIR.search(Path(f).parent.name) and not FOLD_DIR.search(Path(f).parent.name).group(2)]
        if not runs:
            continue
        ek = "eval_vote" if model == "vote" else "eval"
        d = {"n_folds": len(runs)}
        for met in ("balanced_acc", "drone_auroc", "macro_f1"):
            d[f"random_{met}"], d[f"random_{met}_std"], _ = _ms([r[ek]["full_track"].get(met) for r in runs])
            g = temporal_summary.get(f"main/{model}", {})
            d[f"grouped_{met}"] = g.get(f"full_{met}")
            if d[f"random_{met}"] is not None and d[f"grouped_{met}"] is not None:
                d[f"inflation_{met}"] = d[f"random_{met}"] - d[f"grouped_{met}"]
        d["random_bacc_1s"] = _ms([r[ek]["by_horizon"]["10"]["balanced_acc"] for r in runs])[0]
        d["grouped_bacc_1s"] = temporal_summary.get(f"main/{model}", {}).get("by_horizon", {}).get(10, {}).get("balanced_acc")
        res[model] = d
    det = {}
    for f in sorted(glob.glob(str(pdir / "det_eval" / "*" / "fold*.json"))):
        p = Path(f)
        tag, fold = p.parent.name, p.stem
        g = out / "det_eval" / tag / f"{fold}.json"
        r = load_json(f)["overall"]
        det[f"{tag}/{fold}"] = {"random_map50": r["map50"], "random_f1": r["macro_f1"],
                                "grouped_map50": load_json(g)["overall"]["map50"] if g.exists() else None,
                                "grouped_f1": load_json(g)["overall"]["macro_f1"] if g.exists() else None}
    res["detection"] = det
    return res


# ---------------------------------------------------------------------------
# 로봇개
# ---------------------------------------------------------------------------
ROBOT_METHODS = ["none", "image", "imu", "fusion", "imu_poor", "fusion_poor", "oracle"]
ROBOT_LABEL = {"none": "No compensation", "image": "Image (phase corr.)", "imu": "IMU (gyro)", "fusion": "IMU + image",
               "imu_poor": "Uncalibrated IMU", "fusion_poor": "Uncalibrated IMU + image", "oracle": "Oracle"}


def robot_summary(out: Path) -> dict:
    files = sorted(glob.glob(str(out / "robot" / "fold*_L*.json")))
    if not files:
        return {}
    by: dict[str, list] = {}
    for f in files:
        L = Path(f).stem.split("_L")[1]
        by.setdefault(L, []).append(load_json(f))
    res = {}
    for L, runs in sorted(by.items(), key=lambda kv: float(kv[0])):
        d = {"n_folds": len(runs), "n_clips": int(sum(len(r["per_clip"]) for r in runs)),
             "det_map50": _ms([r["detection"]["map50"] for r in runs])[0],
             "det_f1": _ms([r["detection"]["macro_f1"] for r in runs])[0],
             "image_reliable_frac": _ms([r.get("image_reliable_frac") for r in runs])[0], "methods": {}}
        for meth in ROBOT_METHODS:
            rows = [r["methods"].get(meth, {}) for r in runs]
            g = lambda path: _ms([_get(x, path) for x in rows])[0]   # noqa: E731
            d["methods"][meth] = {
                "stab_100ms": g(["stab_rel_100ms_pct"]), "stab_1s": g(["stab_rel_1s_pct"]), "stab_cum": g(["stab_err_pct"]),
                "mota": g(["mot", "mota"]), "idf1": g(["mot", "idf1"]), "coverage": g(["mot", "coverage"]),
                "track_bacc": g(["id", "track_bacc"]), "fa_per_min": g(["id", "false_alarms_per_min"]),
                "drone_recall": g(["id", "drone_track_recall"]),
                "ade_kalman": g(["forecast", "ade_kalman"]), "ade_flow": g(["forecast", "ade_flow"]),
                "inview_flow": g(["gimbal", "in_view_flow"]), "inview_last": g(["gimbal", "in_view_last"]),
                "rms_flow": g(["gimbal", "rms_flow"])}
        res[L] = d
    return res


def _get(d, path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d if isinstance(d, (int, float)) else None


def fig_robot(rs: dict, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    if not rs:
        return
    style.setup()
    Ls = sorted(rs, key=float)
    x = [float(L) for L in Ls]
    col = {"none": style.MUTED, "image": style.SLOTS[0], "imu": style.SLOTS[1], "fusion": style.SLOTS[2], "oracle": style.INK}
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.35), constrained_layout=True)
    style.line(axes[0], x, [rs[L]["det_map50"] for L in Ls], style.INK2)
    axes[0].set_title("Detection mAP50", loc="left"); axes[0].set_ylim(bottom=0)
    panels = ((axes[1], "stab_100ms", "Stabilization error, 0.1 s"), (axes[2], "mota", "Tracking MOTA"),
              (axes[3], "inview_flow", "Target in zoom view (%)"))
    for ax, key, title in panels:
        for meth, c in col.items():
            y = [rs[L]["methods"][meth][key] for L in Ls]
            if all(v is None for v in y) or (key == "stab_100ms" and meth == "oracle"):
                continue
            y = [v * 100 if (v is not None and key == "inview_flow") else v for v in y]
            ls = "--" if meth == "oracle" else "-"
            style.line(ax, x, y, c, ROBOT_LABEL[meth] if ax is axes[2] else None, linestyle=ls)
        ax.set_title(title, loc="left")
    axes[1].set_ylabel("% of image width")
    for ax in axes:
        ax.set_xticks(x)
    fig.supxlabel("Gait pitch amplitude (degrees)", fontsize=8.5, color=style.INK2)
    fig.legend(loc="outside upper center", ncol=5, fontsize=7.5, handlelength=2.2)
    style.save(fig, figdir / "fig_robot")


# ---------------------------------------------------------------------------
# LaTeX 매크로·표
# ---------------------------------------------------------------------------
LEVEL_WORD = {"0": "Zero", "0.5": "Half", "1": "One", "2": "Two", "3": "Three"}
METH_WORD = {"none": "None", "image": "Image", "imu": "Imu", "fusion": "Fusion", "imu_poor": "ImuPoor",
             "fusion_poor": "FusionPoor", "oracle": "Oracle"}
MODEL_WORD = {"frame": "Frame", "vote": "Vote", "meanpool": "Meanpool", "gru": "Gru", "transformer": "Transformer"}


def extra_macros(S: dict) -> str:
    L = []

    def add(name, v, nd=3, pct=False):
        if v is None:
            return
        val = f"{v * 100:.1f}" if pct else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
        L.append(f"\\newcommand{{\\R{name}}}{{{val}}}")

    bs = S.get("bootstrap", {})
    for h, d in bs.items():
        hw = {"10": "Ten", "30": "Thirty", "full": "Full"}[h]
        add(f"BootN{hw}", d["n_clips"])
        for mo, st in d["models"].items():
            for k, kw in (("balanced_acc", "Bacc"), ("drone_auroc", "Auc")):
                add(f"Boot{MODEL_WORD[mo]}{kw}{hw}Lo", st[k]["lo"]); add(f"Boot{MODEL_WORD[mo]}{kw}{hw}Hi", st[k]["hi"])
        for key, dd in d["diffs"].items():
            pair, k = key.split(":")
            a, b = pair.split("-")
            kw = "Bacc" if k == "balanced_acc" else "Auc"
            t = f"Diff{MODEL_WORD[a]}{MODEL_WORD[b]}{kw}{hw}"
            add(t, dd["diff"]); add(t + "Lo", dd["lo"]); add(t + "Hi", dd["hi"]); add(t + "P", dd["p"], 3)
    for mo, d in S.get("temporal_replicates", {}).items():
        add(f"Rep{MODEL_WORD[mo]}SeedSd", d["seed_sd"]); add(f"Rep{MODEL_WORD[mo]}FoldSd", d["fold_sd"])
        add(f"Rep{MODEL_WORD[mo]}Mean", d["mean"]); add(f"Rep{MODEL_WORD[mo]}Seeds", d["n_seeds"])
    for key, d in S.get("temporal_subsets_extra", {}).items():
        var, mo = key.split("/")
        t = "".join(p.title() for p in var.split("_")) + MODEL_WORD[mo]
        for sub, sw in (("camera_static", "Static"), ("camera_moving", "Moving"), ("neighbor_in_train", "Nb"), ("isolated", "Iso")):
            if sub in d:
                add(f"Sub{t}{sw}Bacc", d[sub]["balanced_acc"]); add(f"Sub{t}{sw}N", d[sub]["n"])
    pr = S.get("protocol", {})
    lk = pr.get("leak", {})
    if lk:
        add("LeakGrouped", lk["grouped"]["frac_test_clips_with_neighbor_in_train"], pct=True)
        add("LeakRandom", lk["random"]["frac_test_clips_with_neighbor_in_train"], pct=True)
    for mo in ("frame", "vote", "meanpool", "gru", "transformer"):
        d = pr.get(mo)
        if not d:
            continue
        add(f"Prot{MODEL_WORD[mo]}RandomBacc", d.get("random_balanced_acc")); add(f"Prot{MODEL_WORD[mo]}GroupedBacc", d.get("grouped_balanced_acc"))
        add(f"Prot{MODEL_WORD[mo]}InflBacc", d.get("inflation_balanced_acc"))
        add(f"Prot{MODEL_WORD[mo]}RandomAuc", d.get("random_drone_auroc")); add(f"Prot{MODEL_WORD[mo]}InflAuc", d.get("inflation_drone_auroc"))
    for key, d in pr.get("detection", {}).items():
        t = "".join(ch for ch in key.split("/")[0].title() if ch.isalpha())
        add(f"ProtDet{t}Random", d["random_map50"]); add(f"ProtDet{t}Grouped", d["grouped_map50"])
    rs = S.get("robot", {})
    for Lv, d in rs.items():
        lw = LEVEL_WORD.get(Lv)
        if not lw:
            continue
        add(f"RobDetMap{lw}", d["det_map50"]); add(f"RobN{lw}", d["n_clips"]); add(f"RobImgRel{lw}", d["image_reliable_frac"], pct=True)
        for meth, x in d["methods"].items():
            mw = METH_WORD[meth]
            add(f"RobStab{mw}{lw}", x["stab_100ms"], 2); add(f"RobStabSec{mw}{lw}", x["stab_1s"], 2)
            add(f"RobMota{mw}{lw}", x["mota"]); add(f"RobIdf{mw}{lw}", x["idf1"])
            add(f"RobBacc{mw}{lw}", x["track_bacc"]); add(f"RobFa{mw}{lw}", x["fa_per_min"], 2)
            add(f"RobAdeK{mw}{lw}", x["ade_kalman"], 2); add(f"RobAdeF{mw}{lw}", x["ade_flow"], 2)
            add(f"RobView{mw}{lw}", x["inview_flow"], pct=True)
    return "\n".join(L) + "\n"


def _f(v, nd=3):
    return "--" if v is None else f"{v:.{nd}f}"


def extra_tables(S: dict, ldir: Path) -> None:
    ldir.mkdir(parents=True, exist_ok=True)
    rs = S.get("robot", {})
    if rs:
        Ls = [L for L in ("1", "2") if L in rs] or sorted(rs, key=float)[-2:]
        body = []
        for meth in ROBOT_METHODS:
            cells = []
            for L in Ls:
                x = rs[L]["methods"][meth]
                cells += [_f(x["stab_100ms"], 2), _f(x["mota"], 2), _f(x["track_bacc"], 2), _f(x["ade_kalman"], 2),
                          _f(None if x["inview_flow"] is None else x["inview_flow"] * 100, 1)]
            body.append(f"{ROBOT_LABEL[meth]} & " + " & ".join(cells) + " \\\\")
        head = " & ".join(f"\\multicolumn{{5}}{{c}}{{피치 진폭 {L}°}}" for L in Ls)
        rule = "".join(f"\\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}" for i in range(len(Ls)))
        sub = " & ".join(["안정화 & MOTA & bAcc & ADE & 유지"] * len(Ls))
        (ldir / "tab_robot.tex").write_text(
            "\\begin{table*}[t]\n\\centering\n\\caption{로봇개 탑재 시나리오: 보행 흔들림 수준별 카메라 운동 보정 방법 비교(고정 카메라 테스트 클립, "
            "검출기는 흔들림 없이 학습한 그대로). 안정화: 0.1초 동안의 안정화 오차 변화(영상 폭 \\%), bAcc: 트랙 4클래스 균형정확도, "
            "ADE: 칼만 1초 예측 오차(\\%), 유지: 지연 200ms PTZ 줌 화면 안 유지율(\\%, 흐름정합 예측).}\n\\label{tab:robot}\n\\small\n"
            f"\\begin{{tabular}}{{@{{}}l{'ccccc' * len(Ls)}@{{}}}}\n\\toprule\n & {head} \\\\\n{rule}\n보정 방법 & {sub} \\\\\n\\midrule\n"
            + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n", encoding="utf-8")
    pr = S.get("protocol", {})
    rows = [(MODEL_WORD[mo], pr[mo]) for mo in ("vote", "meanpool", "gru", "transformer") if mo in pr]
    if rows:
        body = [f"{style.MODEL_LABEL[k.lower()] if k.lower() in style.MODEL_LABEL else k} & {_f(d.get('grouped_balanced_acc'))} & "
                f"{_f(d.get('random_balanced_acc'))} & {_f(d.get('inflation_balanced_acc'))} & {_f(d.get('grouped_drone_auroc'))} & "
                f"{_f(d.get('random_drone_auroc'))} \\\\" for k, d in rows]
        for key, d in pr.get("detection", {}).items():
            body.append(f"검출 {key.split('/')[0]} (mAP50, fold 0) & {_f(d['grouped_map50'])} & {_f(d['random_map50'])} & "
                        f"{_f(None if d['grouped_map50'] is None else d['random_map50'] - d['grouped_map50'])} & & \\\\")
        lk = pr.get("leak", {})
        cap = ""
        if lk:
            cap = (f" 인접 번호 클립이 학습 쪽에 있는 테스트 클립 비율: 본 분할 {lk['grouped']['frac_test_clips_with_neighbor_in_train'] * 100:.0f}\\%, "
                   f"무작위 {lk['random']['frac_test_clips_with_neighbor_in_train'] * 100:.0f}\\%.")
        (ldir / "tab_protocol.tex").write_text(
            "\\begin{table}[t]\n\\centering\n\\caption{분할 방식에 따른 점수 차이(같은 모델·설정, 5-fold 평균). 무작위: 클립 단위 층화 무작위 분할."
            + cap + "}\n\\label{tab:protocol}\n\\small\n\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
            "& \\multicolumn{3}{c}{bAcc(트랙 전체)} & \\multicolumn{2}{c}{드론 AUROC} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
            "모델 & 본 분할 & 무작위 & 차이 & 본 분할 & 무작위 \\\\\n\\midrule\n" + "\n".join(body)
            + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")
