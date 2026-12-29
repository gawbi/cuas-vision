"""전체 실험 실행기.

사용 예
  python run_all.py --profile quick                 # 15분 동작 확인
  python run_all.py --profile cpu                   # GPU 없는 축소 실험
  python run_all.py --profile core --device 0       # 본 실험(노트북 GPU)
  python run_all.py --profile core --device 0 --shard 0/2   # 노트북 2대로 검출기 학습 분담(1번 기기)
  python run_all.py --profile core --stages det,det_infer   # 일부 단계만
각 단계는 결과 파일이 이미 있으면 건너뛰므로, 끊겨도 같은 명령을 다시 실행하면 이어서 진행한다.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

STAGES = ["prepare", "frames", "gt_tracks", "det", "det_infer", "det_eval", "zeroshot", "embed", "temporal",
          "foundation", "forecast", "gimbal", "pipeline", "probes", "robot", "protocol", "report", "demo"]


def load_profile(name: str) -> dict:
    cfg = yaml.safe_load((Path(__file__).parent / "configs" / "profiles.yaml").read_text(encoding="utf-8"))
    prof = cfg[name]
    prof["common"] = cfg["common"]
    prof["name"] = name
    return prof


def det_jobs(prof: dict) -> list[tuple[dict, int, str]]:
    """(설정, fold, 태그) 작업 목록 — --shard i/n 이면 j % n == i 인 작업만 이 기기에서 실행."""
    jobs = []
    for c in prof["det"]:
        c = dict(c)
        folds = c.pop("folds")
        tag = c.pop("tag", None) or f"{Path(c['model']).stem}_{''.join(c.get('sensors', ['IR', 'V']))}"
        for k in folds:
            jobs.append((c, k, tag))
    return jobs


def quick_subset(m: pd.DataFrame) -> pd.DataFrame:
    """센서×클래스×거리 칸마다 1개(fold 0에서 1개 + 학습용 1개) → 동작 확인용 소규모."""
    keep = []
    for _, g in m.groupby(["sensor", "cls", "bin"]):
        keep += g[g.fold == 0].clip_id.head(1).tolist() + g[g.fold != 0].clip_id.head(1).tolist()
    return m[m.clip_id.isin(keep)].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="quick", choices=["quick", "cpu", "core", "extended"])
    ap.add_argument("--stages", default="all", help="쉼표로 구분한 단계 목록 또는 all")
    ap.add_argument("--device", default="auto", help="cpu, 0(=cuda:0) 등")
    ap.add_argument("--shard", default="0/1", help="i/n — 검출기 학습·추론 작업을 n대 기기 중 i번째 몫만 실행")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch-scale", type=float, default=1.0,
                    help="검출기 배치 크기 배율(8GB GPU는 0.5 권장 — 메모리 부족 오류 방지)")
    ap.add_argument("--folds", default=None,
                    help="쉼표 목록(예: 0,1) — 이번 실행에서 temporal·forecast·gimbal 단계가 처리할 fold만 고름(나눠 돌리기용)")
    args = ap.parse_args()
    only_folds = None if args.folds is None else {int(x) for x in args.folds.split(",")}

    def pick(folds):  # --folds 로 고른 fold만(없으면 전부)
        return [k for k in folds if only_folds is None or k in only_folds]

    from cuas.common import CACHE_DIR, env_info, get_device, get_logger, results_dir, save_json, set_seed

    log = get_logger()
    prof = load_profile(args.profile)
    device = get_device(args.device)
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    # --stages all 이면 프로필에 적힌 단계 목록(없으면 전체)을 쓴다 — 예: lora 프로필은 파운데이션 비교에 필요한 단계만
    stages = (prof.get("stages") or STAGES) if args.stages == "all" else args.stages.split(",")
    out = results_dir(args.profile)
    set_seed(prof["common"]["seed"])
    log.info(f"프로필={args.profile} 장치={device} 단계={stages} 샤드={shard_i}/{shard_n}")
    save_json({"env": env_info(), "profile": args.profile, "device": device, "started": time.ctime()}, out / "meta.json")
    import torch

    if device == "cpu":
        torch.set_num_threads(max(1, args.workers))

    def manifest() -> pd.DataFrame:
        m = pd.read_csv(CACHE_DIR / "manifest.csv", keep_default_na=False)
        return quick_subset(m) if args.profile == "quick" else m

    timings = {}
    for st in stages:
        t0 = time.time()
        log.info(f"=== 단계: {st} ===")
        if st == "prepare":
            from cuas.data.prepare import prepare
            from cuas.data.splits import check_no_leak, make_folds

            if not (CACHE_DIR / "manifest.csv").exists() or "fold" not in pd.read_csv(CACHE_DIR / "manifest.csv", nrows=1).columns:
                mm = prepare(workers=args.workers)
                frozen = Path(__file__).parent / "configs" / "splits.csv"
                if frozen.exists():   # 논문과 같은 분할을 쓰도록 고정 파일 우선(sklearn 버전 차이로 분할이 바뀌는 것 방지)
                    sp = pd.read_csv(frozen)
                    mm = mm.drop(columns=[c for c in sp.columns if c != "clip_id" and c in mm.columns]).merge(sp, on="clip_id")
                else:
                    mm = make_folds(mm)
                check_no_leak(mm)
                mm.to_csv(CACHE_DIR / "manifest.csv", index=False)
        elif st == "frames":
            from cuas.data.frames import extract_frames

            extract_frames(manifest(), workers=args.workers)
        elif st == "gt_tracks":
            from cuas.data.gt_tracks import build_gt_tracks

            build_gt_tracks(manifest(), workers=args.workers)
        elif st == "det":
            from cuas.det.train import train_detector

            for j, (c, k, tag) in enumerate(det_jobs(prof)):
                if j % shard_n != shard_i:
                    continue
                c = {**c, "device": device if device != "cpu" else "cpu",
                     "batch": max(2, int(c["batch"] * args.batch_scale))}
                if device.startswith("cuda"):
                    c["device"] = device.split(":")[1]
                train_detector(manifest(), k, c, out / "det", tag)
        elif st == "det_infer":
            from cuas.det.infer import infer_clips

            m = manifest()
            for j, (c, k, tag) in enumerate(det_jobs(prof)):
                if j % shard_n != shard_i:
                    continue
                w = out / "det" / tag / f"fold{k}" / "weights" / "best.pt"
                if not w.exists():
                    log.info(f"  {tag} fold{k}: 가중치 없음 → 건너뜀"); continue
                cache = out / "det_cache" / tag
                test_rows = m[m.fold == k].to_dict("records")
                val_rows = m[(m.fold != k) & (m[f"val_of_{k}"] == 1)].to_dict("records")
                infer_clips(w, test_rows, cache / "test", c["imgsz"], device, stride=prof["common"]["track_stride"])
                infer_clips(w, val_rows, cache / f"val_fold{k}", c["imgsz"], device, stride=prof["common"]["det_eval_stride"])
        elif st == "det_eval":
            from cuas.det.evaluate import evaluate_detector

            m = manifest()
            # (아래에서 det_jobs마다 OOF 캐시를 평가)
            for c, k, tag in det_jobs(prof):
                cache = out / "det_cache" / tag
                dst = out / "det_eval" / tag / f"fold{k}.json"
                if dst.exists() or not (cache / "test").exists():
                    continue
                te = [c_ for c_ in m[m.fold == k].clip_id if (cache / "test" / f"{c_}.npz").exists()]
                va = [c_ for c_ in m[(m.fold != k) & (m[f"val_of_{k}"] == 1)].clip_id if (cache / f"val_fold{k}" / f"{c_}.npz").exists()]
                res = evaluate_detector(m, te, va, cache / "test", prof["common"]["det_eval_stride"], cache / f"val_fold{k}")
                res["tag"], res["fold"] = tag, k
                save_json(res, dst)
                o = res["overall"]
                log.info(f"  {tag} fold{k}: mAP50={o['map50']:.3f} mAP50-95={o['map50_95']:.3f} F1={o['macro_f1']:.3f} (thr {o['conf_thr']:.2f})")
        elif st == "zeroshot":
            from cuas.det import evaluate as E
            from cuas.zeroshot.yoloe import load_yoloe, zeroshot_clips

            m = manifest()
            folds = [0] if args.profile in ("quick", "cpu") else prof["common"]["folds"]
            model = None
            for k in folds:
                rows = m[m.fold == k].to_dict("records")
                cache = out / "zeroshot" / "cache"
                if not all((cache / f"{r['clip_id']}.npz").exists() for r in rows):
                    try:
                        model = model or load_yoloe(device=device)
                    except Exception as e:  # noqa: BLE001 — CLIP 토크나이저(Git 필요)가 없으면 이 기준선만 건너뜀
                        log.info(f"  YOLOE 제로샷 건너뜀: {e}  (README의 선택 설치 참고)")
                        break
                    zeroshot_clips(model, rows, cache, prof["common"]["det_eval_stride"], device=device)
            clips = [c for c in m[m.fold.isin(folds)].clip_id if (out / "zeroshot" / "cache" / f"{c}.npz").exists()]
            if clips:
                res = E.evaluate_detector(m, clips, [], out / "zeroshot" / "cache", prof["common"]["det_eval_stride"])
                save_json(res, out / "zeroshot" / "metrics.json")
                log.info(f"  YOLOE 제로샷 mAP50={res['overall']['map50']:.3f}")
        elif st == "embed":
            from cuas.embed.train import embed_all_gt, knn_probe, train_embedder

            m = manifest()
            e = prof["embed"]
            folds = [0] if args.profile == "quick" else prof["common"]["folds"]
            inst_folds = folds if args.profile in ("core", "extended") else folds[:1]
            for k in folds:
                for mode in (["class", "instance"] if k in inst_folds else ["class"]):
                    w = train_embedder(m, k, mode, out / "embed" / mode, epochs=e["epochs"], steps=e.get("steps", 100), device=device)
                    npz = out / "embed" / mode / f"emb_fold{k}.npz"
                    embed_all_gt(m, k, w, npz, device)
                    if not (out / "embed" / mode / f"knn_fold{k}.json").exists():
                        save_json(knn_probe(m, k, npz), out / "embed" / mode / f"knn_fold{k}.json")
        elif st == "temporal":
            from cuas.temporal.train import VARIANTS, run_fold

            m = manifest()
            t = prof["temporal"]
            variants = list(VARIANTS) if args.profile != "quick" else ["main"]
            vfolds = t.get("variant_folds", t["folds"])  # 절제 변형을 돌릴 fold(cpu 프로필은 fold 0만)
            for k in pick(t["folds"]):
                run_fold(m, k, out / "embed" / "class" / f"emb_fold{k}.npz", out / "temporal", t,
                         variants if k in vfolds else ["main"], device)
            for rep in range(1, t.get("replicates", 0) + 1):   # 시드를 바꾼 반복 학습(본 모델 4종) → 시드 분산
                for k in pick(t["folds"]):
                    run_fold(m, k, out / "embed" / "class" / f"emb_fold{k}.npz", out / "temporal", t, ["main"], device,
                             replicate=rep)
        elif st == "protocol":
            # 분할 방식 대조: 시간순 묶음(본 실험) vs 클립 무작위(흔한 방식) — 같은 설정으로 다시 학습해 누수 효과를 잰다
            from cuas.data.splits import neighbor_leak, random_split_manifest
            from cuas.embed.train import embed_all_gt, train_embedder
            from cuas.temporal.train import run_fold

            m = manifest()
            pc = prof.get("protocol")
            if pc:
                frozen = Path(__file__).parent / "configs" / "splits_random.csv"
                if frozen.exists() and args.profile != "quick":   # quick은 부분집합이라 그 안에서 새로 나눈다
                    sp = pd.read_csv(frozen)
                    mr = m.drop(columns=[c for c in sp.columns if c != "clip_id"]).merge(sp, on="clip_id")
                else:
                    mr = random_split_manifest(m)
                pdir = out / "protocol"
                save_json({"grouped": neighbor_leak(m), "random": neighbor_leak(mr)}, pdir / "leak.json")
                e, t = prof["embed"], prof["temporal"]
                for k in pick(pc["folds"]):
                    w = train_embedder(mr, k, "class", pdir / "embed" / "class", epochs=e["epochs"], steps=e.get("steps", 100),
                                       device=device)
                    npz = pdir / "embed" / "class" / f"emb_fold{k}.npz"
                    embed_all_gt(mr, k, w, npz, device)
                    run_fold(mr, k, npz, pdir / "temporal", t, ["main"], device, models_only=pc.get("models"))
                if pc.get("det"):
                    from cuas.det.evaluate import evaluate_detector
                    from cuas.det.infer import infer_clips
                    from cuas.det.train import train_detector

                    for c, k, tag in det_jobs({"det": pc["det"]}):
                        c = {**c, "device": device if device == "cpu" else device.split(":")[1],
                             "batch": max(2, int(c["batch"] * args.batch_scale))}
                        train_detector(mr, k, c, pdir / "det", tag)
                        w = pdir / "det" / tag / f"fold{k}" / "weights" / "best.pt"
                        cache = pdir / "det_cache" / tag
                        infer_clips(w, mr[mr.fold == k].to_dict("records"), cache / "test", c["imgsz"], device,
                                    stride=prof["common"]["det_eval_stride"])
                        val = mr[(mr.fold != k) & (mr[f"val_of_{k}"] == 1)]
                        infer_clips(w, val.to_dict("records"), cache / f"val_fold{k}", c["imgsz"], device,
                                    stride=prof["common"]["det_eval_stride"])
                        dst = pdir / "det_eval" / tag / f"fold{k}.json"
                        if not dst.exists():
                            res = evaluate_detector(mr, mr[mr.fold == k].clip_id.tolist(), val.clip_id.tolist(), cache / "test",
                                                    prof["common"]["det_eval_stride"], cache / f"val_fold{k}")
                            save_json(res, dst)
                            log.info(f"  [무작위 분할] {tag} fold{k}: mAP50={res['overall']['map50']:.3f}")
        elif st == "forecast":
            from cuas.forecast.train import run_fold

            m = manifest()
            f = prof["forecast"]
            for k in pick(f["folds"]):
                run_fold(m, k, out / "forecast", f, device=device)
            if args.profile != "quick" and pick([0]):   # 카메라 운동 보정을 끈 대조 실험(fold 0)
                run_fold(m, 0, out / "forecast", f, models=["det", "flow"], device=device, compensate=False, tag="no_comp")
        elif st == "gimbal":
            from cuas.ptz.sim import run_gimbal

            m = manifest()
            for k in pick(prof["forecast"]["folds"]):
                dst = out / "gimbal" / f"fold{k}.json"
                if not dst.exists():
                    save_json(run_gimbal(m, k, out / "forecast" / "main", device=device), dst)
        elif st == "pipeline":
            from cuas.track.pipeline import run_pipeline

            m = manifest()
            for c, k, tag in det_jobs(prof):
                cache = out / "det_cache" / tag / "test"
                dst = out / "pipeline" / tag / f"fold{k}"
                model_pt = out / "temporal" / "main" / "transformer" / f"fold{k}" / "model.pt"
                if (dst / "metrics.json").exists() or not cache.exists() or not model_pt.exists():
                    continue
                te = m[m.fold == k]
                if not all((cache / f"{c_}.npz").exists() for c_ in te.clip_id):
                    continue
                r = run_pipeline(m, k, cache, out / "embed", out / "temporal", dst, prof["common"]["track_stride"], device)
                log.info(f"  {tag} fold{k}: 트랙 {r['n_tracks']}개, 오경보/분 TT={r.get('transformer', {}).get('false_alarms_per_min')}")
        elif st == "robot":
            from cuas.common import load_json
            from cuas.robot.experiment import run_robot

            m = manifest()
            rc = prof.get("robot")
            jobs = {(tag, k): c for c, k, tag in det_jobs(prof)}
            for k in pick(rc["folds"]) if rc else []:
                c = jobs.get((rc["det_tag"], k))
                w = out / "det" / rc["det_tag"] / f"fold{k}" / "weights" / "best.pt"
                need = [w, out / "embed" / "class" / f"fold{k}.pt",
                        out / "temporal" / "main" / "transformer" / f"fold{k}" / "model.pt",
                        out / "forecast" / "main" / f"fold{k}" / "metrics.json"]
                if c is None or not all(p.exists() for p in need):
                    log.info(f"  로봇개 실험 fold{k}: 선행 단계 결과 없음 → 건너뜀"); continue
                if (out / "robot" / f"fold{k}.json").exists():
                    continue
                ev = out / "det_eval" / rc["det_tag"] / f"fold{k}.json"
                thr = load_json(ev)["overall"]["conf_thr"] if ev.exists() else 0.25
                run_robot(m, k, w, c["imgsz"], out / "embed", out / "temporal", out / "forecast" / "main", out / "robot",
                          rc["levels"], device, prof["common"]["track_stride"], thr, rc.get("max_clips"))
        elif st == "probes":
            from cuas.probes.shortcuts import background_probe, tabular_probes

            m = manifest()
            if not (out / "probes" / "tabular.json").exists():
                save_json(tabular_probes(m), out / "probes" / "tabular.json")
            if not (out / "probes" / "background.json").exists():
                folds = [0] if args.profile == "quick" else prof["common"]["folds"]
                save_json(background_probe(m, epochs=2 if args.profile == "quick" else 6, folds=folds, device=device),
                          out / "probes" / "background.json")
        elif st == "foundation":
            # 파운데이션 모델 외형 인코더: DINOv2(HuggingFace) 고정 vs LoRA 미세조정 → 같은 Track Transformer로 비교
            from cuas.embed.foundation import embed_all_gt_foundation, train_foundation
            from cuas.embed.train import knn_probe
            from cuas.temporal.train import run_fold

            fc = prof.get("foundation")
            if not fc:
                log.info("  이 프로필에는 foundation 설정이 없음 → 건너뜀")
                continue
            m = manifest()
            t = {**prof["temporal"], **fc.get("temporal", {})}
            for k in pick(fc.get("folds", prof["common"]["folds"])):
                for mode in fc.get("modes", ["frozen", "lora"]):
                    d = out / "foundation" / mode
                    w = train_foundation(m, k, mode, fc, d, device)
                    npz = d / f"emb_fold{k}.npz"
                    embed_all_gt_foundation(m, k, mode, fc, w, npz, device)
                    if not (d / f"knn_fold{k}.json").exists():
                        save_json(knn_probe(m, k, npz), d / f"knn_fold{k}.json")
                    run_fold(m, k, npz, d / "temporal", t, ["main"], device, models_only=fc.get("models", ["frame", "transformer"]))
        elif st == "report":
            from cuas.data.audit import run_audit
            from cuas.report.aggregate import aggregate
            from cuas.report.foundation import foundation_report

            if not (out / "data_audit.json").exists():
                run_audit(manifest(), out / "data_audit.json")
            if prof.get("det"):            # 검출기를 돌리지 않는 프로필(lora)은 파운데이션 비교 요약만
                aggregate(out, manifest(), prof)
            if (out / "foundation").exists():
                fc = prof.get("foundation", {})
                foundation_report(out, manifest(), tuple(fc.get("folds", prof["common"]["folds"])))
        elif st == "demo":
            from cuas.viz.demo import render_demo

            render_demo(out, manifest(), device=device)
        timings[st] = round(time.time() - t0, 1)
        save_json(timings, out / "timings.json")
    log.info(f"완료: {timings}")


if __name__ == "__main__":
    main()
