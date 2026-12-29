"""외형 인코더 비교 요약: 작은 CNN(처음부터 학습) vs DINOv2(고정) vs DINOv2+LoRA.

같은 fold·같은 SupCon 학습·같은 Track Transformer 설정에서 인코더만 바꿨으므로, 차이는 인코더에서 온다.
- kNN: 테스트 fold 크롭을 학습 fold 크롭의 최근접 10개로 분류한 균형 정확도(임베딩 자체의 품질)
- TT : 그 임베딩을 입력으로 한 Track Transformer의 트랙 균형 정확도(1초 관측, 트랙 전체)
- 짝지은 부트스트랩: 5개 fold의 테스트 클립을 모두 모아(OOF) 같은 클립에서 LoRA − CNN 차이를 2,000번 재표집

출력: summary/foundation.json, summary/latex/foundation.tex(\\RFm… 매크로), summary/latex/tab_foundation.tex,
      summary/figs/fig_foundation.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common import CLASS_TO_ID, get_logger, load_json, save_json

log = get_logger()
ENCODERS = (("cnn", "작은 CNN (처음부터)", "Cnn"), ("frozen", "DINOv2 고정", "Frozen"), ("lora", "DINOv2 + LoRA", "Lora"))


def _paths(out: Path, enc: str) -> tuple[Path, Path]:
    """(임베딩 폴더, Track Transformer 결과 폴더)."""
    if enc == "cnn":
        return out / "embed" / "class", out / "temporal" / "main"
    return out / "foundation" / enc, out / "foundation" / enc / "temporal" / "main"


def _bacc(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(4) if (y == c).any()]))


def _oof_pred(tdir: Path, model: str, folds, ycls: dict) -> dict:
    """fold 밖 예측: 트랙 전체(마지막 시점) 로짓의 argmax. argmax는 온도 보정과 무관하다."""
    pred = {}
    for k in folds:
        f = tdir / model / f"fold{k}" / "test_logits.npz"
        if not f.exists():
            continue
        z = np.load(f)
        for cid in z.files:
            if cid in ycls:
                pred[cid] = int(np.asarray(z[cid])[-1].argmax())
    return pred


def foundation_summary(out: Path, m, folds=(0, 1, 2, 3, 4), n_boot: int = 2000, seed: int = 0) -> dict:
    ycls = dict(zip(m.clip_id, m.cls.map(CLASS_TO_ID)))
    res = {}
    for enc, label, _ in ENCODERS:
        edir, tdir = _paths(out, enc)
        knn = [load_json(edir / f"knn_fold{k}.json")["knn_balanced_acc"] for k in folds if (edir / f"knn_fold{k}.json").exists()]
        tt_full, tt_one, vote_full = [], [], []
        for k in folds:
            f = tdir / "transformer" / f"fold{k}" / "metrics.json"
            if f.exists():
                ev = load_json(f)["eval"]
                tt_full.append(ev["full_track"]["balanced_acc"]); tt_one.append(ev["by_horizon"]["10"]["balanced_acc"])
            f = tdir / "frame" / f"fold{k}" / "metrics.json"
            if f.exists() and "eval_vote" in load_json(f):
                vote_full.append(load_json(f)["eval_vote"]["full_track"]["balanced_acc"])
        if not knn and not tt_full:
            continue
        params = None
        if enc == "cnn":
            from ..embed.model import EmbedNet

            n = sum(p.numel() for p in EmbedNet().parameters())
            params = {"total": n, "trainable": n, "lora": 0, "head": n}
        else:
            tj = edir / f"fold{folds[0]}_train.json"
            params = load_json(tj).get("params") if tj.exists() else None
        stat = lambda v: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)} if v else None
        res[enc] = {"label": label, "knn": stat(knn), "tt_full": stat(tt_full), "tt_one": stat(tt_one),
                    "vote_full": stat(vote_full), "params": params}
    # 짝지은 부트스트랩: 같은 클립에서 (frozen|lora) − cnn 의 트랙 전체 균형 정확도 차이
    base = _oof_pred(_paths(out, "cnn")[1], "transformer", folds, ycls)
    rng = np.random.default_rng(seed)
    for enc in ("frozen", "lora"):
        other = _oof_pred(_paths(out, enc)[1], "transformer", folds, ycls)
        common = sorted(set(base) & set(other))
        if len(common) < 20:
            continue
        y = np.array([ycls[c] for c in common])
        a = np.array([other[c] for c in common]); b = np.array([base[c] for c in common])
        idx = rng.integers(0, len(common), (n_boot, len(common)))
        d = np.array([_bacc(y[i], a[i]) - _bacc(y[i], b[i]) for i in idx])
        point = _bacc(y, a) - _bacc(y, b)
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        res[enc]["vs_cnn"] = {"diff": point, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                              "p": p, "n_clips": len(common)}
    return res


def _fmt(v, nd=3):
    return "--" if v is None else f"{v:.{nd}f}"


def _pm(s):
    return "--" if not s else (f"{s['mean']:.3f}" + (f"\\,$\\pm$\\,{s['sd']:.3f}" if s["n"] > 1 else ""))


def write_outputs(res: dict, sd: Path) -> None:
    """매크로·표·그림. 매크로 이름은 영문자만(LaTeX 제어어 규칙)."""
    L = []

    def add(name, v, nd=3):
        if v is None:
            return
        assert name.isalpha(), name
        L.append(f"\\newcommand{{\\R{name}}}{{{v:.{nd}f}}}" if isinstance(v, float) else f"\\newcommand{{\\R{name}}}{{{v}}}")

    for enc, _, w in ENCODERS:
        r = res.get(enc)
        if not r:
            continue
        for key, kw in (("knn", "Knn"), ("tt_full", "Tt"), ("tt_one", "TtOne"), ("vote_full", "Vote")):
            if r[key]:
                add(f"Fm{w}{kw}", r[key]["mean"]); add(f"Fm{w}{kw}Sd", r[key]["sd"])
        if r.get("params"):
            pr = r["params"]
            add(f"Fm{w}Trainable", f"{pr['trainable']:,}"); add(f"Fm{w}Total", f"{pr['total']:,}")
            add(f"Fm{w}TrainablePct", 100 * pr["trainable"] / pr["total"], 2)
        if "vs_cnn" in r:
            v = r["vs_cnn"]
            add(f"Fm{w}Diff", v["diff"]); add(f"Fm{w}DiffLo", v["lo"]); add(f"Fm{w}DiffHi", v["hi"])
            L.append(f"\\newcommand{{\\RFm{w}DiffP}}{{{'$<$0.001' if v['p'] < 0.001 else '$=$' + format(v['p'], '.3f')}}}")
    (sd / "latex").mkdir(parents=True, exist_ok=True)
    (sd / "latex" / "foundation.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    body = []
    for enc, label, _ in ENCODERS:
        r = res.get(enc)
        if not r:
            continue
        pr = r.get("params") or {}
        tr = (f"{pr['trainable'] / 1e6:.2f}M / {pr['total'] / 1e6:.{1 if pr['total'] >= 1e7 else 2}f}M") if pr else "--"
        body.append(f"{label} & {tr} & {_pm(r['knn'])} & {_pm(r['tt_one'])} & {_pm(r['tt_full'])} \\\\")
    (sd / "latex" / "tab_foundation.tex").write_text(
        "\\begin{table}[t]\n\\centering\n\\caption{외형 인코더 비교(같은 SupCon 학습·같은 Track Transformer, 5-fold 평균$\\pm$표준편차). "
        "학습 파라미터는 학습한 수/전체 수.}\n\\label{tab:foundation}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n인코더 & 학습/전체 & kNN bAcc & TT 1초 & TT 전체 \\\\\n\\midrule\n"
        + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")
    fig_foundation(res, sd / "figs")


def fig_foundation(res: dict, figdir: Path) -> None:
    import matplotlib.pyplot as plt

    from . import style

    encs = [e for e, _, _ in ENCODERS if e in res]
    if not encs:
        return
    style.setup()
    names = {"cnn": "Small CNN\n(from scratch)", "frozen": "DINOv2\n(frozen)", "lora": "DINOv2\n+ LoRA"}
    col = {"cnn": style.MUTED, "frozen": style.SLOTS[0], "lora": style.SLOTS[1]}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), constrained_layout=True)
    for ax, key, title in ((axes[0], "knn", "Crop kNN balanced acc."), (axes[1], "tt_full", "Track Transformer bAcc (full track)")):
        xs = np.arange(len(encs))
        ms = [res[e][key]["mean"] if res[e][key] else np.nan for e in encs]
        es = [res[e][key]["sd"] if res[e][key] else 0 for e in encs]
        ax.bar(xs, ms, yerr=es, color=[col[e] for e in encs], width=0.62, capsize=3, error_kw={"elinewidth": 1, "ecolor": style.INK2})
        for x, v in zip(xs, ms):
            if np.isfinite(v):
                ax.text(x, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=style.INK2)
        ax.set_xticks(xs); ax.set_xticklabels([names[e] for e in encs], fontsize=7.5)
        ax.set_ylim(0, 1); ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
        ax.axhline(0.25, color=style.MUTED, lw=0.8, ls=":")
    figdir.mkdir(parents=True, exist_ok=True)
    style.save(fig, figdir / "fig_foundation")


def foundation_report(out: Path, m, folds=(0, 1, 2, 3, 4)) -> dict:
    res = foundation_summary(out, m, folds)
    if not res:
        log.info("  파운데이션 비교: 결과 없음 → 건너뜀")
        return res
    sd = out / "summary"
    sd.mkdir(parents=True, exist_ok=True)
    save_json(res, sd / "foundation.json")
    write_outputs(res, sd)
    for enc, label, _ in ENCODERS:
        r = res.get(enc)
        if r and r["tt_full"]:
            log.info(f"  [{label}] kNN {r['knn']['mean'] if r['knn'] else float('nan'):.3f}  TT 전체 {r['tt_full']['mean']:.3f}"
                     + (f"  (− CNN {r['vs_cnn']['diff']:+.3f} [{r['vs_cnn']['lo']:+.3f}, {r['vs_cnn']['hi']:+.3f}])" if "vs_cnn" in r else ""))
    return res
