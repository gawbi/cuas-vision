"""결과 집계: 모든 metrics.json → 요약 JSON, 표(csv·LaTeX), 그림(pdf·png), 논문용 숫자 매크로.

원칙: 논문·슬라이드의 숫자는 오직 이 모듈이 만든 파일에서만 가져온다(손으로 옮겨 적지 않음).
없는 결과는 건너뛰고, LaTeX 매크로가 정의되지 않으면 논문에 '??'로 보여서 빈칸이 숨지 않는다.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..common import CLASSES, CLASS_TO_ID, get_logger, load_json, save_json
from ..temporal.train import HORIZONS, metrics_from_probs, probs_at
from . import style

log = get_logger()
MODELS = ["frame", "vote", "meanpool", "gru", "transformer"]


def _mean_std(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (None, None, 0)


# ---------------------------------------------------------------------------
# 식별(temporal)
# ---------------------------------------------------------------------------
def load_temporal(out: Path) -> dict:
    """fold 단위 결과(시드 반복 fold{k}_r{r}은 제외 — extra.replicate_summary에서 따로 집계)."""
    import re

    res = {}
    for f in sorted(glob.glob(str(out / "temporal" / "*" / "*" / "fold*" / "metrics.json"))):
        if not re.fullmatch(r"fold\d+", Path(f).parent.name):
            continue
        r = load_json(f)
        res.setdefault((r["variant"], r["model"]), []).append(r)
    return res


def temporal_summary(T: dict) -> dict:
    out = {}
    for (var, model), runs in T.items():
        keys = [(model, "eval")] + ([("vote", "eval_vote")] if model == "frame" else [])
        for name, ek in keys:
            d = {"n_folds": len(runs), "params": runs[0]["params"], "by_horizon": {}}
            for n in HORIZONS:
                row = {}
                for metric in ("balanced_acc", "macro_f1", "drone_auroc", "far_at_r90", "far_at_r95", "recall_at_r90"):
                    mu, sd, _ = _mean_std([r[ek]["by_horizon"][str(n)].get(metric) for r in runs])
                    row[metric], row[metric + "_std"] = mu, sd
                d["by_horizon"][n] = row
            for metric in ("balanced_acc", "macro_f1", "drone_auroc"):
                mu, sd, _ = _mean_std([r[ek]["full_track"].get(metric) for r in runs])
                d[f"full_{metric}"], d[f"full_{metric}_std"] = mu, sd
            if "eval_shuffled" in runs[0]:
                mu, sd, _ = _mean_std([r["eval_shuffled"]["balanced_acc"] for r in runs])
                d["shuffled_full_balanced_acc"], d["shuffled_full_balanced_acc_std"] = mu, sd
            out[f"{var}/{name}"] = d
    return out


def temporal_subsets(out: Path, m: pd.DataFrame, horizons=(10, 30, 90)) -> dict:
    """OOF 로짓을 모아 거리·센서·출처·카메라 운동별 지표(전 fold 합산)."""
    meta = m.set_index("clip_id")
    res = {}
    for model in ("frame", "meanpool", "gru", "transformer"):
        logits, ys, clips = [], [], []
        for k in range(5):
            d = out / "temporal" / "main" / model / f"fold{k}"
            if not (d / "test_logits.npz").exists():
                continue
            mt = load_json(d / "metrics.json")
            temp = mt["eval"]["temperature"]
            z = np.load(d / "test_logits.npz")
            for cid in z.files:
                logits.append((z[cid], temp)); ys.append(CLASS_TO_ID[meta.at[cid, "cls"]]); clips.append(cid)
        if not logits:
            continue
        names = [model] + (["vote"] if model == "frame" else [])
        for name in names:
            for n in horizons:
                P = np.stack([probs_at([l], t if name != "vote" else 1.0, n, vote=(name == "vote"))[0] for l, t in logits])
                y = np.array(ys)
                sub = {}
                for key in ("bin", "sensor", "source", "camera_moving"):
                    for val in sorted(meta.loc[clips, key].astype(str).unique()):
                        sel = meta.loc[clips, key].astype(str).values == val
                        if sel.sum() >= 8:
                            sub[f"{key}={val}"] = metrics_from_probs(P[sel], y[sel])
                sel = (meta.loc[clips, "camera_moving"].values == 0) & (meta.loc[clips, "source"].values == "own")
                sub["static_own"] = metrics_from_probs(P[sel], y[sel])
                sub["all"] = metrics_from_probs(P, y)
                res[f"{name}@{n}"] = sub
    return res


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
def fig_time_to_decision(ts: dict, subsets: dict, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    x = np.array(HORIZONS) / 10.0
    ax = axes[0]
    for model in MODELS:
        d = ts.get(f"main/{model}")
        if not d:
            continue
        y = [d["by_horizon"][n]["balanced_acc"] for n in HORIZONS]
        sd = [d["by_horizon"][n]["balanced_acc_std"] or 0 for n in HORIZONS]
        c = style.MODEL_COLOR[model]
        style.line(ax, x, y, c, style.MODEL_LABEL[model])
        ax.fill_between(x, np.array(y) - sd, np.array(y) + sd, color=c, alpha=0.10, linewidth=0)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.3, 1, 3, 9]); ax.set_xticklabels(["0.1", "0.3", "1", "3", "9"])
    ax.set_xlabel("Observed time since track start (s)"); ax.set_ylabel("Balanced accuracy (4 classes)")
    ax.set_title("All clips (mean ± sd over 5 folds)", loc="left")
    ax.legend(loc="lower right")
    ax = axes[1]
    bins = ["CLOSE", "MEDIUM", "DISTANT"]
    for model, c in (("transformer", style.MODEL_COLOR["transformer"]), ("vote", style.MODEL_COLOR["vote"])):
        vals = [subsets.get(f"{model}@90", {}).get(f"bin={b}", {}).get("balanced_acc") for b in bins]
        xs = np.arange(3) + (-0.14 if model == "transformer" else 0.14)
        ax.bar(xs, [v or 0 for v in vals], width=0.26, color=c, label=style.MODEL_LABEL[model], edgecolor="white",
               linewidth=1.5)
        for xi, v in zip(xs, vals):
            if v is not None:
                ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=style.INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels([b.title() for b in bins]); ax.set_ylim(0, 1)
    ax.set_title("By distance bin, 9 s observed (pooled OOF)", loc="left"); ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    style.save(fig, figdir / "fig_time_to_decision")


def fig_far(ts: dict, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    style.setup()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    x = np.array(HORIZONS) / 10.0
    for model in MODELS:
        d = ts.get(f"main/{model}")
        if not d:
            continue
        y = [d["by_horizon"][n]["far_at_r90"] for n in HORIZONS]
        style.line(ax, x, y, style.MODEL_COLOR[model], style.MODEL_LABEL[model])
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.3, 1, 3, 9]); ax.set_xticklabels(["0.1", "0.3", "1", "3", "9"])
    ax.set_xlabel("Observed time (s)"); ax.set_ylabel("False-alarm rate at 90% drone recall")
    ax.set_ylim(bottom=0); ax.legend(loc="upper right", fontsize=7)
    style.save(fig, figdir / "fig_far")


def fig_ablation(ts: dict, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    style.setup()
    rows = [("Full model", "main/transformer", "full_balanced_acc"),
            ("Shuffled order (test)", "main/transformer", "shuffled_full_balanced_acc"),
            ("No noise augmentation", "no_aug/transformer", "full_balanced_acc"),
            ("Appearance only", "appearance/transformer", "full_balanced_acc"),
            ("Motion only (compensated)", "motion/transformer", "full_balanced_acc"),
            ("Motion only (raw image)", "motion_raw/transformer", "full_balanced_acc"),
            ("Size only", "size/transformer", "full_balanced_acc")]
    rows = [(n, ts[k].get(f), ts[k].get(f + "_std")) for n, k, f in rows if k in ts and ts[k].get(f) is not None]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.6, 0.32 * len(rows) + 0.7))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], xerr=[r[2] or 0 for r in rows], height=0.55, color=style.SLOTS[0],
            error_kw={"ecolor": style.MUTED, "elinewidth": 1, "capsize": 2})
    for yi, r in zip(y, rows):
        ax.text(r[1] + (r[2] or 0) + 0.015, yi, f"{r[1]:.2f}", va="center", fontsize=7.5, color=style.INK2)
    ax.axvline(0.25, color=style.MUTED, linewidth=1)
    ax.text(0.255, y[0] + 0.45, "chance", fontsize=7, color=style.MUTED)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1)
    ax.set_xlabel("Balanced accuracy, full track (mean ± sd, 5 folds)"); ax.grid(axis="y", visible=False)
    style.save(fig, figdir / "fig_ablation")


def fig_probes(probes: dict, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    tab, bg = probes.get("tabular", {}), probes.get("background", {})
    rows = []
    for k, name in (("camera_motion", "Camera motion only"), ("metadata", "File metadata only"), ("size", "Box size only")):
        if k in tab:
            rows.append((name, tab[k]["IR"], tab[k]["V"]))
    if bg:
        rows.append(("Background only (target masked)", bg.get("background_only_bacc_IR"), bg.get("background_only_bacc_V")))
    if not rows:
        return
    style.setup()
    fig, ax = plt.subplots(figsize=(4.6, 0.42 * len(rows) + 0.8))
    y = np.arange(len(rows))[::-1]
    for j, (sensor, off) in enumerate((("IR", -0.17), ("V", 0.17))):
        vals = [r[1 + j] or 0 for r in rows]
        ax.barh(y - off, vals, height=0.3, color=style.SENSOR_COLOR[sensor], label="Thermal IR" if sensor == "IR" else "Visible")
        for yi, v in zip(y - off, vals):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7, color=style.INK2)
    ax.axvline(0.25, color=style.MUTED, linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1)
    ax.set_xlabel("Balanced accuracy without looking at the target (chance = 0.25)")
    ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    style.save(fig, figdir / "fig_probes")


def fig_forecast(fs: dict, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    order = [k for k in ("cv_last", "kalman", "det", "cvae", "gan", "ddpm", "flow_1step", "flow_10step") if k in fs]
    if not order:
        return
    style.setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for ax, (metric, title) in zip(axes, (("ade", "ADE, K=1 (% width)"), ("min_fde", "minFDE@20 (% width)"),
                                          ("es", "Energy score (% width)"))):
        vals = [fs[k]["all"][metric] for k in order]
        sds = [fs[k]["all"].get(metric + "_std") or 0 for k in order]
        x = np.arange(len(order))
        ax.bar(x, vals, yerr=sds, width=0.6, color=[style.FC_COLOR[k] for k in order], edgecolor="white", linewidth=1.5,
               error_kw={"ecolor": style.MUTED, "elinewidth": 1, "capsize": 2})
        ax.set_xticks(x); ax.set_xticklabels([style.FC_LABEL[k] for k in order], rotation=55, ha="right", fontsize=7)
        ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
    style.save(fig, figdir / "fig_forecast")


def fig_gimbal(gs: dict, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    if not gs:
        return
    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    lats = sorted(gs, key=lambda s: int(s.split("_")[1].rstrip("ms")))
    x = [int(s.split("_")[1].rstrip("ms")) for s in lats]
    names = {"last": ("Last observation", style.SLOTS[3]), "kalman": ("CV Kalman", style.SLOTS[0]),
             "det": ("Deterministic", style.SLOTS[1]), "flow": ("Flow (1 step)", style.SLOTS[5])}
    for ax, metric, ylab in ((axes[0], "in_view", "Target inside 5× zoom view (%)"), (axes[1], "rms", "Centering error RMS (% width)")):
        for k, (lab, c) in names.items():
            y = [gs[s].get(k, {}).get(metric) for s in lats]
            if all(v is None for v in y):
                continue
            y = [v * 100 if (v is not None and metric == "in_view") else v for v in y]
            style.line(ax, x, y, c, lab)
        ax.set_xlabel("Observation latency (ms)"); ax.set_ylabel(ylab); ax.set_xticks(x)
    axes[0].legend(loc="lower left", fontsize=7)
    style.save(fig, figdir / "fig_gimbal")


def fig_data(m: pd.DataFrame, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    x = np.arange(len(CLASSES))
    for j, s in enumerate(("IR", "V")):
        g = m[m.sensor == s]
        cnt = [int((g.cls == c).sum()) for c in CLASSES]
        mov = [float(g[g.cls == c].camera_moving.mean()) * 100 for c in CLASSES]
        off = -0.18 if s == "IR" else 0.18
        lab = "Thermal IR" if s == "IR" else "Visible"
        axes[0].bar(x + off, cnt, width=0.34, color=style.SENSOR_COLOR[s], label=lab, edgecolor="white", linewidth=1.5)
        axes[1].bar(x + off, mov, width=0.34, color=style.SENSOR_COLOR[s], label=lab, edgecolor="white", linewidth=1.5)
        for xi, v in zip(x + off, mov):
            axes[1].text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=7, color=style.INK2)
    for ax, t in zip(axes, ("Clips per class", "Clips with a panning camera (%)")):
        ax.set_xticks(x); ax.set_xticklabels([c.title() for c in CLASSES]); ax.set_title(t, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right")
    style.save(fig, figdir / "fig_data")


# ---------------------------------------------------------------------------
# 표·매크로
# ---------------------------------------------------------------------------
def _fmt(v, nd=3):
    return "--" if v is None else f"{v:.{nd}f}"


def latex_macros(S: dict) -> str:
    """\\newcommand{\\R...}{값} 목록. 이름은 영문 대소문자만(숫자 불가)."""
    lines = []

    def add(name, v, nd=3, pct=False):
        if v is None:
            return
        val = f"{v * 100:.1f}" if pct else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
        lines.append(f"\\newcommand{{\\R{name}}}{{{val}}}")

    au = S.get("audit", {})
    for key, d in au.get("camera", {}).items():   # 예: V_AIRPLANE → \RCamVAirplane (이동 카메라 %)
        s, c = key.split("_", 1)
        lines.append(f"\\newcommand{{\\RCam{s}{c.title()}}}{{{d['moving_frac'] * 100:.0f}}}")
    for key, v in au.get("box_width_px_median_by_bin", {}).items():
        s, b = key.split("_", 1)
        lines.append(f"\\newcommand{{\\RBox{s}{b.title()}}}{{{v:.1f}}}")
    a = au.get("decoder", {})
    if a:
        add("RefFrames", f"{a['ref']['frames']:,}"); add("RefBoxes", f"{a['ref']['boxes']:,}")
        add("RefMismatch", a["ref"]["length_mismatch_clips"]); add("RefLost", a["ref"]["clips_losing_boxes"])
        add("OurFrames", f"{a['ours']['frames']:,}"); add("OurBoxes", f"{a['ours']['primary_boxes']:,}")
        add("OurObjects", f"{a['ours']['all_objects']:,}"); add("MultiFrames", f"{a['ours']['multi_object_frames']:,}")
        add("MultiClips", a["ours"]["multi_object_clips"]); add("OtherObjs", a["ours"]["other_class_objects"])
    ts = S.get("temporal", {})
    word = {1: "One", 3: "Three", 5: "Five", 10: "Ten", 15: "Fifteen", 30: "Thirty", 60: "Sixty", 90: "Ninety"}
    for key, d in ts.items():
        var, model = key.split("/")
        tag = "".join(p.title() for p in var.split("_")) + model.title()
        for n in HORIZONS:
            h = d["by_horizon"][n]
            add(f"{tag}Bacc{word[n]}", h["balanced_acc"]); add(f"{tag}Far{word[n]}", h["far_at_r90"])
            add(f"{tag}Auc{word[n]}", h["drone_auroc"])
        add(f"{tag}BaccFull", d.get("full_balanced_acc")); add(f"{tag}BaccFullSd", d.get("full_balanced_acc_std"))
        add(f"{tag}FoneFull", d.get("full_macro_f1"))
        add(f"{tag}Params", f"{d['params'] / 1e6:.2f}M")
        if d.get("shuffled_full_balanced_acc") is not None:
            add(f"{tag}Shuffled", d["shuffled_full_balanced_acc"])
    fs = S.get("forecast", {})
    for k, d in fs.items():
        tag = "".join(p.title() for p in k.replace("1step", "one").replace("10step", "ten").split("_"))
        for metric in ("ade", "fde", "min_ade", "min_fde", "es", "cover90", "nll"):
            add(f"Fc{tag}{metric.replace('_', '').title()}", d["all"].get(metric), 2)
    det = S.get("detection", {})
    for tag, d in det.items():
        t = "".join(ch for ch in tag.title() if ch.isalpha())
        add(f"Det{t}Map", d.get("map50")); add(f"Det{t}MapCoco", d.get("map50_95")); add(f"Det{t}Fone", d.get("macro_f1"))
    zs = S.get("zeroshot", {})
    if zs:
        add("ZsMap", zs["overall"]["map50"]); add("ZsFone", zs["overall"]["macro_f1"])
    pr = S.get("probes", {})
    for k in ("camera_motion", "metadata", "size"):
        if k in pr.get("tabular", {}):
            t = "".join(p.title() for p in k.split("_"))
            add(f"Probe{t}IR", pr["tabular"][k]["IR"]); add(f"Probe{t}V", pr["tabular"][k]["V"])
    bg = pr.get("background", {})
    add("ProbeBgIR", bg.get("background_only_bacc_IR")); add("ProbeBgV", bg.get("background_only_bacc_V"))
    add("ProbeSrcAuc", bg.get("source_auroc_V"))
    g = S.get("gimbal", {})
    for lat, d in g.items():
        t = {"latency_0ms": "Zero", "latency_100ms": "Hundred", "latency_200ms": "TwoHundred", "latency_400ms": "FourHundred"}.get(lat)
        if not t:
            continue
        for k, v in d.items():
            add(f"Gim{k.title()}{t}", v.get("in_view"), pct=True)
    return "\n".join(lines) + "\n"


def _pm(mu, sd, nd=3):
    if mu is None:
        return "--"
    return f"{mu:.{nd}f}" + (f"\\,$\\pm$\\,{sd:.{nd}f}" if sd else "")


def latex_tables(S: dict, m: pd.DataFrame, prof_name: str, ldir: Path) -> None:
    ldir.mkdir(parents=True, exist_ok=True)
    # --- 데이터 표 ---
    rows = []
    for s, sname in (("IR", "열화상"), ("V", "가시광")):
        for c in CLASSES:
            g = m[(m.sensor == s) & (m.cls == c)]
            n_b = [int((g.bin == b).sum()) for b in ("CLOSE", "MEDIUM", "DISTANT")]
            yt = int((g.source == "youtube").sum())
            rows.append(f"{sname if c == 'DRONE' else ''} & {c.title()} & {n_b[0]} & {n_b[1]} & {n_b[2]} & {len(g)} & {yt if yt else '--'} \\\\")
        if s == "IR":
            rows.append("\\midrule")
    (ldir / "tab_data.tex").write_text(
        "\\begin{table}[t]\n\\centering\n\\caption{센서·클래스·거리 구간별 클립 수(각 10초·30fps). 유튜브: 인터넷 출처 클립 수.}\n"
        "\\label{tab:data}\n\\small\n\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\n센서 & 클래스 & 근거리 & 중거리 & 원거리 & 계 & 유튜브 \\\\\n\\midrule\n"
        + "\n".join(rows) + f"\n\\midrule\n\\multicolumn{{5}}{{l}}{{합계(프레임 {int(m.n_video_frames.sum()):,})}} & {len(m)} & {int((m.source == 'youtube').sum())} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")
    # --- 검출 표 ---
    det = S.get("detection", {})
    if det:
        names = {"yolo11n_IRV": "YOLO11n", "yolo11s_IRV": "YOLO11s", "rtdetr-l_IRV": "RT-DETR-L",
                 "yolo11s_IR": "YOLO11s (IR만)", "yolo11s_V": "YOLO11s (V만)", "yolo11s_V_noyt": "YOLO11s (V, 유튜브 제외)",
                 "yolo11s_IRV_320": "YOLO11s (320px)"}
        body = []
        for tag, d in det.items():
            pc = d["per_class"]
            body.append(f"{names.get(tag, tag)} ({d['n_folds']}-fold) & {_pm(d['map50'], d.get('map50_std'))} & "
                        f"{_pm(d['map50_95'], d.get('map50_95_std'))} & {_pm(d['macro_f1'], d.get('macro_f1_std'))} & "
                        + " & ".join(_fmt(pc[c]["ap50"], 2) for c in CLASSES) + " \\\\")
        zs = S.get("zeroshot")
        if zs:
            pc = zs["overall"]["per_class"]
            body.append(f"YOLOE-11S 제로샷(텍스트) & {_fmt(zs['overall']['map50'])} & {_fmt(zs['overall']['map50_95'])} & "
                        f"{_fmt(zs['overall']['macro_f1'])} & " + " & ".join(_fmt(pc.get(c, {}).get('ap50'), 2) for c in CLASSES) + " \\\\")
        bins = []
        for tag, d in det.items():
            br = d["breakdown"]
            cells = [_fmt(br.get(f"bin={b}", {}).get("map50"), 2) for b in ("CLOSE", "MEDIUM", "DISTANT")] + \
                    [_fmt(br.get(f"sensor={s}", {}).get("map50"), 2) for s in ("IR", "V")]
            bins.append(f"{names.get(tag, tag)} & " + " & ".join(cells) + " \\\\")
        (ldir / "tab_det.tex").write_text(
            "\\begin{table*}[t]\n\\centering\n\\caption{검출 성능(테스트 fold, 1장/초 평가 프레임). 평균$\\pm$표준편차는 fold 간. "
            "F1은 내부 검증에서 고른 신뢰도 임계값 기준. 오른쪽: 거리·센서별 mAP50.}\n\\label{tab:det}\n\\small\n"
            "\\begin{tabular}{@{}lccc cccc@{}}\n\\toprule\n모델 & mAP50 & mAP50-95 & F1 & 드론 & 새 & 항공기 & 헬기 \\\\\n\\midrule\n"
            + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\\hfill\n"
            "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n모델 & 근 & 중 & 원 & IR & V \\\\\n\\midrule\n" + "\n".join(bins)
            + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n", encoding="utf-8")
    # --- 식별 표 ---
    ts = S.get("temporal", {})
    if ts:
        body = []
        for model in MODELS:
            d = ts.get(f"main/{model}")
            if not d:
                continue
            h = d["by_horizon"]
            star = "\\textbf" if model == "transformer" else ""
            name = style.MODEL_LABEL[model]
            body.append(f"{star}{{{name}}} & {d['params'] / 1e6:.2f}M & " + " & ".join(
                _pm(h[n]["balanced_acc"], h[n]["balanced_acc_std"]) for n in (1, 10, 30, 90)) +
                f" & {_fmt(h[10]['drone_auroc'])} & {_fmt(h[10]['far_at_r90'])} & {_fmt(h[30]['far_at_r90'])} \\\\")
        (ldir / "tab_id.tex").write_text(
            "\\begin{table*}[t]\n\\centering\n\\caption{식별 성능(GT 궤적+검출기 잡음 흉내 입력, 5-fold 평균$\\pm$표준편차). "
            "bAcc: 4클래스 균형 정확도, AUROC: 드론 대 나머지, FAR: 드론 재현율 90\\%가 되도록 검증에서 정한 임계값에서 비드론 클립을 드론으로 판정한 비율.}\n"
            "\\label{tab:id}\n\\small\n\\begin{tabular}{@{}lr cccc ccc@{}}\n\\toprule\n"
            "& & \\multicolumn{4}{c}{bAcc (관측 시간)} & AUROC & \\multicolumn{2}{c}{FAR@R90} \\\\\n"
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}\n모델 & 파라미터 & 0.1초 & 1초 & 3초 & 9초 & 1초 & 1초 & 3초 \\\\\n\\midrule\n"
            + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n", encoding="utf-8")
    # --- 예측 표 ---
    fs = S.get("forecast", {})
    if fs:
        order = [k for k in ("cv_last", "ca", "kalman", "det", "cvae", "gan", "ddpm", "flow_1step", "flow_10step") if k in fs]
        best = {met: min(fs[k]["all"][met] for k in order) for met in ("ade", "fde", "min_ade", "min_fde", "es", "nll")}
        def cell(k, met, nd=2):
            v = fs[k]["all"][met]
            s_ = _fmt(v, nd)
            return f"\\textbf{{{s_}}}" if met in best and v == best[met] else s_
        body = [f"{style.FC_LABEL[k]} & " + " & ".join(cell(k, met) for met in ("ade", "fde", "min_ade", "min_fde", "es", "nll"))
                + f" & {_fmt(fs[k]['all']['cover90'], 2)} & {_fmt(fs[k].get('ms_per_window'), 2)} \\\\" for k in order]
        (ldir / "tab_fc.tex").write_text(
            "\\begin{table*}[t]\n\\centering\n\\caption{1초 앞 궤적 예측(카메라 운동 보정 좌표, 단위: 영상 폭의 \\%, 5-fold 평균). "
            "ADE/FDE는 표본 평균 예측, min은 20개 표본 중 최선, ES는 에너지 점수, NLL은 최종 위치의 KDE 음의 로그우도, "
            "포함률은 90\\% 예측 원 안에 정답이 든 비율(0.9에 가까울수록 보정이 좋음), ms는 창 하나당 CPU 추론 시간.}\n"
            "\\label{tab:fc}\n\\small\n\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
            "모델 & ADE & FDE & minADE$_{20}$ & minFDE$_{20}$ & ES & NLL & 포함률$_{90}$ & ms \\\\\n\\midrule\n"
            + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n", encoding="utf-8")
    # --- 종단 시스템 표 ---
    pipe = S.get("pipeline", {})
    if pipe:
        body = []
        for tag, runs in pipe.items():
            def avg(path):
                vals = []
                for r in runs:
                    v = r
                    for p in path:
                        v = v.get(p, {}) if isinstance(v, dict) else None
                    vals.append(v if isinstance(v, (int, float)) else None)
                return _mean_std(vals)[0]
            body.append(f"{tag} ({len(runs)} fold) & {_fmt(avg(['mot_iou', 'mota']))} & {_fmt(avg(['mot_iou', 'idf1']))} & "
                        f"{_fmt(avg(['mot_appearance', 'idf1']))} & {_fmt(avg(['detector_vote', 'track_bacc']))} & "
                        f"{_fmt(avg(['transformer', 'track_bacc']))} & {_fmt(avg(['detector_vote', 'false_alarms_per_min']), 2)} & "
                        f"{_fmt(avg(['transformer', 'false_alarms_per_min']), 2)} \\\\")
        (ldir / "tab_pipe.tex").write_text(
            "\\begin{table*}[t]\n\\centering\n\\caption{종단 시스템(검출→추적→식별) 평가. MOTA·IDF1은 표적 1개 클립, IDF1(외형)은 인스턴스 임베딩을 연관에 섞은 추적기. "
            "트랙 bAcc는 GT와 겹치는 트랙의 4클래스 균형 정확도, 오경보/분은 드론이 아닌 트랙(배경 오검출 포함)을 드론으로 판정한 횟수를 영상 길이로 나눈 값.}\n"
            "\\label{tab:pipe}\n\\small\n\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
            "& \\multicolumn{3}{c}{추적} & \\multicolumn{2}{c}{트랙 bAcc} & \\multicolumn{2}{c}{오경보/분} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n검출기 & MOTA & IDF1 & IDF1(외형) & 검출 투표 & TT & 검출 투표 & TT \\\\\n\\midrule\n"
            + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n", encoding="utf-8")


def hparam_table(prof: dict, ldir: Path) -> None:
    det = "; ".join(f"{d['model'].replace('.pt', '')} {d['imgsz']}px, {d['epochs']}ep, batch {d['batch']}" for d in prof["det"])
    t, f, e = prof["temporal"], prof["forecast"], prof["embed"]
    rows = [
        ("검출기", det + "; SGD/AdamW 자동, cos LR, mosaic(마지막 5ep 끔), scale 0.3, 상하반전 0, 학습 프레임 간격 "
         f"{prof['det'][0]['train_stride']}"),
        ("추적기", "등속 칼만, 신뢰도 높음 0.35 / 낮음 0.08 / 새 트랙 0.45, 완충 IoU $b$=0.5, 최대 미검출 15스텝(1.5초), 최소 3회 확인, 외형 가중 $\\lambda$=0.3"),
        ("외형 임베딩", f"CNN(32→64→128채널) → 128차원, SupCon $\\tau$=0.1, 배치 128, {e['epochs']}ep × {e.get('steps', 100)}스텝, AdamW 1e-3"),
        ("Track Transformer", f"$d$=128, 4층, 4헤드, 드롭아웃 0.1, AdamW 5e-4(wd 0.05), {t['epochs']}ep × 40스텝, 배치 32, 라벨 스무딩 0.05, 온도 보정"),
        ("궤적 예측", f"과거 1초 → 미래 1초(10Hz), 인코더: 인과 트랜스포머 2층 $d$=64, 머리 MLP 256/384, {f['epochs']}ep, 배치 256, AdamW 1e-3, "
         "CVAE $z$=16·$\\beta$=0.5, GAN 잡음 16·다양성 $K$=8, DDPM $T$=100·DDIM 20, 흐름 1/10스텝, 표본 $K$=20"),
        ("가상 PTZ", "줌 창 = 영상 폭의 20\\%, 추종 이득 0.6, 최대 속도 초당 폭의 30\\%, 지연 0/100/200/400ms"),
    ]
    (ldir / "tab_hparams.tex").write_text(
        "\\begin{table}[h]\n\\centering\n\\small\n\\renewcommand{\\arraystretch}{1.2}\n\\begin{tabularx}{\\textwidth}{@{}p{30mm}X@{}}\n\\toprule\n"
        "모듈 & 설정(" + prof["name"] + " 프로필) \\\\\n\\midrule\n" + "\n".join(f"{a} & {b} \\\\" for a, b in rows)
        + "\n\\bottomrule\n\\end{tabularx}\n\\end{table}\n", encoding="utf-8")


def fig_qa_labels(m: pd.DataFrame, figdir: Path) -> None:
    """라벨 복원 검수용 확대 시트(그림 2)."""
    import cv2

    from ..common import CACHE_DIR, RAW_DIR

    colors = [(0, 165, 255), (0, 200, 0), (40, 40, 230), (230, 0, 230)]  # 칸 순서: AIRPLANE, BIRD, DRONE, HELICOPTER (BGR)
    want = [("IR_DRONE_001", 150), ("IR_BIRD_027", 150), ("IR_DRONE_143", 150), ("IR_AIRPLANE_040", 150), ("IR_HELICOPTER_030", 150),
            ("V_DRONE_001", 150), ("V_BIRD_005", 150), ("V_DRONE_106", 150), ("V_AIRPLANE_012", 150), ("V_HELICOPTER_040", 150)]
    tiles = []
    for cid, fidx in want:
        s = cid.split("_")[0]
        vid = RAW_DIR / f"Video_{s}" / f"{cid}.mp4"
        if not vid.exists():
            continue
        objs = load_json(CACHE_DIR / "labels" / f"{cid}.json")["frames"][fidx]
        cap = cv2.VideoCapture(str(vid)); cap.set(cv2.CAP_PROP_POS_FRAMES, fidx); ok, fr = cap.read(); cap.release()
        if not ok or not objs:
            continue
        xs = [o[0] for o in objs] + [o[0] + o[2] for o in objs]; ys = [o[1] for o in objs] + [o[1] + o[3] for o in objs]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        r = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.75 + 12
        x0, y0 = int(max(0, cx - r)), int(max(0, cy - r)); x1, y1 = int(min(fr.shape[1], cx + r)), int(min(fr.shape[0], cy + r))
        crop = fr[y0:y1, x0:x1]; k = 220 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        for bx, by, bw, bh, sl in objs:
            cv2.rectangle(crop, (int((bx - x0) * k), int((by - y0) * k)), (int((bx + bw - x0) * k), int((by + bh - y0) * k)), colors[int(sl)], 2)
        canvas = np.full((220, 220, 3), 255, np.uint8)
        canvas[:crop.shape[0], :crop.shape[1]] = crop
        tiles.append(canvas)
    if len(tiles) >= 10:
        sheet = np.vstack([np.hstack([np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=255) for t in tiles[i:i + 5]]) for i in (0, 5)])
        figdir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(figdir / "fig_qa_labels.png"), sheet)


def aggregate(out: Path, m: pd.DataFrame, prof: dict | None = None) -> dict:
    sd = out / "summary"
    figdir = sd / "figs"
    S: dict = {}
    if (out / "data_audit.json").exists():
        S["audit"] = load_json(out / "data_audit.json")
    fig_data(m, figdir)
    # 검출
    det = {}
    for tagdir in sorted((out / "det_eval").glob("*")) if (out / "det_eval").exists() else []:
        runs = [load_json(f) for f in sorted(tagdir.glob("fold*.json"))]
        if not runs:
            continue
        d = {}
        for key in ("map50", "map50_95", "macro_f1"):
            d[key], d[key + "_std"], d["n_folds"] = _mean_std([r["overall"][key] for r in runs])
        d["per_class"] = {c: {met: _mean_std([r["overall"]["per_class"].get(c, {}).get(met) for r in runs])[0]
                              for met in ("ap50", "f1", "precision", "recall")} for c in CLASSES}
        d["breakdown"] = {k: {met: _mean_std([r.get(k, {}).get(met) for r in runs])[0] for met in ("map50", "macro_f1")}
                          for k in runs[0] if k.startswith(("sensor=", "bin=", "source="))}
        det[tagdir.name] = d
    S["detection"] = det
    if (out / "zeroshot" / "metrics.json").exists():
        S["zeroshot"] = load_json(out / "zeroshot" / "metrics.json")
    # 임베딩
    knn = {}
    for mode in ("class", "instance"):
        v = [load_json(f)["knn_balanced_acc"] for f in sorted(glob.glob(str(out / "embed" / mode / "knn_fold*.json")))]
        if v:
            knn[mode] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
    S["embed_knn"] = knn
    # 식별
    T = load_temporal(out)
    if T:
        S["temporal"] = temporal_summary(T)
        S["temporal_subsets"] = temporal_subsets(out, m)
        fig_time_to_decision(S["temporal"], S["temporal_subsets"], figdir)
        fig_far(S["temporal"], figdir)
        fig_ablation(S["temporal"], figdir)
    # 예측
    fc_runs = [load_json(f) for f in sorted(glob.glob(str(out / "forecast" / "main" / "fold*" / "metrics.json")))]
    if fc_runs:
        fs = {}
        for k in fc_runs[0]["results"]:
            fs[k] = {"all": {}, "by": {}}
            for metric in ("ade", "fde", "min_ade", "min_fde", "es", "cover90", "nll", "miss2"):
                mu, sdv, _ = _mean_std([r["results"][k]["all"][metric] for r in fc_runs if k in r["results"]])
                fs[k]["all"][metric], fs[k]["all"][metric + "_std"] = mu, sdv
            for sub in fc_runs[0]["results"][k]:
                if sub != "all":
                    fs[k]["by"][sub] = {met: _mean_std([r["results"][k][sub][met] for r in fc_runs if k in r["results"]
                                                        and r["results"][k][sub][met] is not None])[0]
                                        for met in ("ade", "min_fde", "es", "cover90")}
            fs[k]["ms_per_window"] = _mean_std([r["ms_per_window"].get(k) for r in fc_runs])[0]
        S["forecast"] = fs
        fig_forecast(fs, figdir)
        nc = sorted(glob.glob(str(out / "forecast" / "no_comp" / "fold*" / "metrics.json")))
        if nc:
            r0 = load_json(nc[0])
            S["forecast_no_comp"] = {k: v["all"] for k, v in r0["results"].items()}
    # 짐벌
    gruns = [load_json(f) for f in sorted(glob.glob(str(out / "gimbal" / "fold*.json")))]
    if gruns:
        g = {}
        for lat in gruns[0]:
            g[lat] = {k: {met: _mean_std([r[lat][k][met] for r in gruns if r[lat].get(k)])[0] for met in ("in_view", "rms")}
                      for k in gruns[0][lat]}
        S["gimbal"] = g
        fig_gimbal(g, figdir)
    # 지름길
    pr = {}
    for k in ("tabular", "background"):
        if (out / "probes" / f"{k}.json").exists():
            pr[k] = load_json(out / "probes" / f"{k}.json")
    S["probes"] = pr
    fig_probes(pr, figdir)
    # 종단 파이프라인
    pipe = {}
    for f in sorted(glob.glob(str(out / "pipeline" / "*" / "fold*" / "metrics.json"))):
        p = Path(f)
        pipe.setdefault(p.parent.parent.name, []).append(load_json(f))
    S["pipeline"] = pipe
    # 논문화용 추가 근거: 시드 반복·부트스트랩 신뢰구간·부분집합·분할 방식 대조·로봇개
    from . import extra

    if T:
        S["temporal_replicates"] = extra.replicate_summary(out / "temporal")
        S["bootstrap"] = extra.bootstrap(out / "temporal", m, [("transformer", "vote"), ("transformer", "gru"),
                                                               ("transformer", "meanpool"), ("transformer", "frame")])
        S["temporal_subsets_extra"] = extra.subset_analysis(out / "temporal", m)
    S["protocol"] = extra.protocol_summary(out, S.get("temporal", {}))
    S["robot"] = extra.robot_summary(out)
    extra.fig_robot(S["robot"], figdir)
    save_json(S, sd / "summary.json")
    (sd / "latex").mkdir(parents=True, exist_ok=True)
    (sd / "latex" / "numbers.tex").write_text(latex_macros(S) + extra.extra_macros(S), encoding="utf-8")
    extra.extra_tables(S, sd / "latex")
    latex_tables(S, m, prof["name"] if prof else out.name, sd / "latex")
    if prof:
        hparam_table(prof, sd / "latex")
    fig_qa_labels(m, figdir)
    log.info(f"요약 저장: {sd}")
    return S
