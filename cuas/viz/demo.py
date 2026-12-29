"""1분 시연 영상 렌더러.

화면 구성(1280×720, 30fps)
  왼쪽: 원본 영상 + 검출 박스(가는 선) + 트랙(ID) + Track Transformer 판정 + 1초 앞 예측 궤적(표본 부채꼴)
  오른쪽 위: 가상 PTZ 5배 줌 화면(지연 200ms, 흐름정합 예측으로 보상)
  오른쪽 아래: 주 트랙의 클래스 확률이 관측 시간에 따라 바뀌는 막대
  드론으로 확정되면 빨간 '드론 식별' 경보, 새·항공기·헬기는 '경보 없음'
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from ..common import CACHE_DIR, CLASSES, CLASS_TO_ID, RAW_DIR, SENSOR_SIZE, get_logger, load_json
from ..embed.model import EmbedNet
from ..forecast.data import OBS
from ..forecast.models import FORECASTERS
from ..forecast.train import _scale_past
from ..ptz.sim import GAIN, VMAX, ZOOM_W, windows_from_obs
from ..temporal.features import FEAT_DIM, feature_mask
from ..temporal.models import TrackTransformer
from ..temporal.train import make_batch
from ..track.pipeline import track_items
from ..track.tracker import run_tracker

log = get_logger()
W, H, FPS = 1280, 720, 30
MAIN = (800, 640)
KO = {"DRONE": "드론", "BIRD": "새", "AIRPLANE": "항공기", "HELICOPTER": "헬기"}
BIN_KO = {"CLOSE": "근거리", "MEDIUM": "중거리", "DISTANT": "원거리"}
COL = {"DRONE": (72, 73, 227), "BIRD": (122, 175, 27), "AIRPLANE": (0, 161, 237), "HELICOPTER": (164, 123, 232)}  # BGR
FONT_CANDIDATES = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc"]


def _font(size: int):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size, index=1 if p.endswith(".ttc") and "Noto" in p else 0)
            except Exception:  # noqa: BLE001
                try:
                    return ImageFont.truetype(p, size)
                except Exception:  # noqa: BLE001
                    pass
    return ImageFont.load_default()


class Text:
    """OpenCV 프레임 위에 한글을 그리기 위한 PIL 도우미."""

    def __init__(self):
        self.cache = {}

    def put(self, img, text, xy, size=22, color=(240, 240, 240), anchor="la"):
        f = self.cache.setdefault(size, _font(size))
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(pil).text(xy, text, font=f, fill=color[::-1], anchor=anchor)
        img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class Writer:
    def __init__(self, path: Path):
        self.path = path
        if shutil.which("ffmpeg"):
            self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                       "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                                       "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                                      stdin=subprocess.PIPE)
            self.cv = None
        else:  # ffmpeg가 없으면 OpenCV 기본 코덱
            self.p, self.cv = None, cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    def write(self, frame):
        if self.p:
            self.p.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.p:
            self.p.stdin.close(); self.p.wait()
        else:
            self.cv.release()


def _card(lines, txt: Text, sub=None):
    img = np.full((H, W, 3), 18, np.uint8)
    y = 250
    for i, (t, s, c) in enumerate(lines):
        txt.put(img, t, (W // 2, y), s, c, anchor="mm")
        y += int(s * 1.7)
    if sub:
        txt.put(img, sub, (W // 2, H - 60), 18, (150, 150, 150), anchor="mm")
    return img


def _prob_bars(img, probs, x0, y0, w, txt: Text, t_sec):
    txt.put(img, f"Track Transformer 판정  (관측 {t_sec:.1f}초)", (x0, y0), 19, (230, 230, 230))
    for i, c in enumerate(CLASSES):
        y = y0 + 38 + i * 42
        txt.put(img, KO[c], (x0, y + 2), 18, (210, 210, 210))
        cv2.rectangle(img, (x0 + 70, y + 6), (x0 + 70 + w, y + 26), (55, 55, 55), -1)
        cv2.rectangle(img, (x0 + 70, y + 6), (x0 + 70 + int(w * probs[i]), y + 26), COL[c], -1)
        txt.put(img, f"{probs[i] * 100:4.0f}%", (x0 + 80 + w, y + 2), 17, (210, 210, 210))


def prepare_clip(row: dict, out: Path, device: str = "cpu") -> dict | None:
    """데모 한 클립에 필요한 것: 트랙, 주 트랙 확률, 예측 표본, 짐벌 경로."""
    det_p = out / "det_cache"
    pref = ["yolo11s_IRV", "yolo11n_IRV", "rtdetr-l_IRV"]   # 주 검출기 우선
    caches = sorted(det_p.glob("*/test"), key=lambda p: pref.index(p.parent.name) if p.parent.name in pref else 99) \
        if det_p.exists() else []
    cache = next((c for c in caches if (c / f"{row['clip_id']}.npz").exists()), None)
    if cache is None:
        return None
    fold = int(row["fold"])
    det = dict(np.load(cache / f"{row['clip_id']}.npz"))
    ego = np.load(CACHE_DIR / "ego" / f"{row['clip_id']}.npz")
    tracks = run_tracker(det, ego["shifts"], 3)
    if not tracks:
        return None
    net = EmbedNet().to(device)
    net.load_state_dict(torch.load(out / "embed" / "class" / f"fold{fold}.pt", map_location=device)); net.eval()
    ck = torch.load(out / "temporal" / "main" / "transformer" / f"fold{fold}" / "model.pt", map_location=device, weights_only=False)
    tt = TrackTransformer(FEAT_DIM, 4).to(device); tt.load_state_dict(ck["state"]); tt.eval()
    items = track_items(row, tracks, net, ego["cum"], device)
    probs = {}
    for it in items:
        X, V = make_batch([it], ck["mu"], ck["sd"], feature_mask(ck["kind"]), ck["compensate"])
        with torch.no_grad():
            probs[it["tid"]] = tt(X, V)[0].softmax(-1).numpy()
    main = max(items, key=lambda it: it["present"].sum())
    # 주 트랙의 1초 앞 예측(흐름정합 20표본) — 카메라 보정 좌표에서 예측 후 화면 좌표로 되돌린다
    fc = {}
    meta = load_json(out / "forecast" / "main" / f"fold{fold}" / "metrics.json")
    flow = FORECASTERS["flow"]().to(device)
    flow.load_state_dict(torch.load(out / "forecast" / "main" / f"flow_fold{fold}.pt", map_location=device)); flow.eval()
    Wimg = SENSOR_SIZE[row["sensor"]][0]
    b = main["boxes"].astype(np.float64)
    ok = main["present"]
    idx = np.where(ok)[0]
    cxy = np.stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    cxy[:, 0] = np.interp(np.arange(len(b)), idx, cxy[idx, 0]); cxy[:, 1] = np.interp(np.arange(len(b)), idx, cxy[idx, 1])
    wh = np.stack([np.interp(np.arange(len(b)), idx, b[idx, 2]), np.interp(np.arange(len(b)), idx, b[idx, 3])], 1)
    comp = (cxy - main["ego"]) * 100.0 / Wimg
    size = np.log(np.maximum(wh, 1) * 100.0 / Wimg)
    ends = np.arange(OBS - 1, len(comp))
    if len(ends):
        past = windows_from_obs(comp, size, row["sensor"], ends)
        with torch.no_grad():
            smp = flow.sample(torch.from_numpy(_scale_past(past, meta["scale"])), 12, steps=1).numpy() * meta["scale"]
        for e, s_ in zip(ends, smp):
            # 예측(보정 좌표, %) → 화면 픽셀: 마지막 관측 위치 기준 + 카메라 이동은 정지로 가정
            fc[int(e)] = cxy[e] + s_ * Wimg / 100.0
    # 가상 PTZ: 지연 200ms(2스텝), 흐름 예측 평균으로 보상
    L = 2
    g = cxy[0].copy() * 100.0 / Wimg
    gim = []
    for t in range(len(cxy)):
        e = t - L
        if e >= OBS - 1 and e in fc:
            aim = fc[e].mean(0)[L - 1] * 100.0 / Wimg
        else:
            aim = cxy[max(0, e)] * 100.0 / Wimg
        g = g + np.clip(GAIN * (aim - g), -VMAX, VMAX)
        gim.append(g * Wimg / 100.0)
    return {"row": row, "det": det, "tracks": tracks, "items": items, "probs": probs, "main": main["tid"],
            "main_frames": main["frames"], "fc": fc, "gim": np.array(gim), "ego": ego["cum"], "centers": cxy}


def render_segment(P: dict, wr: Writer, txt: Text, seconds: float = 10.0, drone_thr: float = 0.6):
    r = P["row"]
    cap = cv2.VideoCapture(str(RAW_DIR / r["video"]))
    sx, sy = MAIN[0] / SENSOR_SIZE[r["sensor"]][0], MAIN[1] / SENSOR_SIZE[r["sensor"]][1]
    det = P["det"]
    tr_by_frame = {}
    for t in P["tracks"]:
        for i, (f, b, mt) in enumerate(zip(t["frames"], t["boxes"], t["matched"])):
            tr_by_frame.setdefault(int(f), []).append((t["tid"], b, mt, i))
    main_steps = {int(f): i for i, f in enumerate(P["main_frames"])}
    last_tr, last_det, last_step = [], np.zeros((0, 4)), 0
    n_out = int(seconds * FPS)
    sensor_ko = "열화상(IR)" if r["sensor"] == "IR" else "가시광"
    for t in range(n_out):
        ok, frame = cap.read()
        if not ok:
            break
        canvas = np.full((H, W, 3), 22, np.uint8)
        view = cv2.resize(frame, MAIN, interpolation=cv2.INTER_LINEAR)
        if t % 3 == 0:
            last_det = det["xywh"][(det["frame"] == t) & (det["conf"] >= 0.25)]
            last_tr = tr_by_frame.get(t, [])
            if t in main_steps:
                last_step = main_steps[t]
        for b in last_det:   # 검출: 가는 회색 박스
            x, y, w, h = b
            cv2.rectangle(view, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), (170, 170, 170), 1)
        alarm = None
        for tid, b, mt, i in last_tr:
            p = P["probs"][tid][min(i, len(P["probs"][tid]) - 1)]
            c = CLASSES[int(p.argmax())]
            x, y, w, h = b
            col = COL[c]
            cv2.rectangle(view, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), col, 2)
            txt.put(view, f"#{tid} {KO[c]} {p.max() * 100:.0f}%", (int(x * sx), max(0, int(y * sy) - 26)), 18, col)
            if tid == P["main"]:
                alarm = (c, p)
        # 지난 1초 궤적(흰 선) + 1초 앞 예측: 표본 8개는 반투명, 평균은 진한 하늘색
        active = P["main_frames"][0] <= t <= P["main_frames"][-1] + 3
        cur = P["centers"][min(last_step, len(P["centers"]) - 1)]
        trail = P["centers"][max(0, last_step - 9):last_step + 1]
        if active and len(trail) > 1:
            cv2.polylines(view, [np.int32(np.c_[trail[:, 0] * sx, trail[:, 1] * sy])], False, (235, 235, 235), 2, cv2.LINE_AA)
        if active and last_step in P["fc"]:
            smp = P["fc"][last_step]
            over = view.copy()
            for s_ in smp[:8]:
                path = np.vstack([cur[None], s_])
                cv2.polylines(over, [np.int32(np.c_[path[:, 0] * sx, path[:, 1] * sy])], False, (240, 200, 110), 1, cv2.LINE_AA)
            view[:] = cv2.addWeighted(over, 0.55, view, 0.45, 0)
            mu = np.vstack([cur[None], smp.mean(0)])
            cv2.polylines(view, [np.int32(np.c_[mu[:, 0] * sx, mu[:, 1] * sy])], False, (255, 210, 90), 2, cv2.LINE_AA)
            cv2.circle(view, (int(mu[-1, 0] * sx), int(mu[-1, 1] * sy)), 4, (255, 210, 90), -1, cv2.LINE_AA)
        canvas[40:40 + MAIN[1], 20:20 + MAIN[0]] = view
        # 가상 PTZ 줌
        Wimg, Himg = SENSOR_SIZE[r["sensor"]]
        g = P["gim"][min(last_step, len(P["gim"]) - 1)]
        zw = ZOOM_W / 100.0 * Wimg
        zh = zw * Himg / Wimg
        x0, y0 = int(np.clip(g[0] - zw / 2, 0, Wimg - zw)), int(np.clip(g[1] - zh / 2, 0, Himg - zh))
        zoom = cv2.resize(frame[y0:y0 + int(zh), x0:x0 + int(zw)], (420, int(420 * Himg / Wimg)), interpolation=cv2.INTER_CUBIC)
        canvas[70:70 + zoom.shape[0], 840:840 + zoom.shape[1]] = zoom
        cv2.rectangle(canvas, (840, 70), (840 + zoom.shape[1], 70 + zoom.shape[0]), (90, 90, 90), 1)
        txt.put(canvas, "가상 PTZ 5배 줌 · 지연 200ms 예측 보상", (840, 40), 17, (200, 200, 200))
        if alarm:
            _prob_bars(canvas, alarm[1], 840, 430, 260, txt, (last_step + 1) * 0.1)
            if alarm[0] == "DRONE" and alarm[1][CLASS_TO_ID["DRONE"]] >= drone_thr:
                cv2.rectangle(canvas, (20, 40), (20 + MAIN[0], 92), (40, 40, 200), -1)
                txt.put(canvas, "드론 식별 — 경보", (36, 48), 28, (255, 255, 255))
            else:
                josa = {"DRONE": "드론으로(확신 낮음)", "BIRD": "새로", "AIRPLANE": "항공기로", "HELICOPTER": "헬기로"}
                txt.put(canvas, f"{josa[alarm[0]]} 식별 — 경보 없음", (36, 50), 24, (220, 220, 220))
        bar = f"{sensor_ko} · {BIN_KO[r['bin']]} · 정답 {KO[r['cls']]} · {r['clip_id']}"
        txt.put(canvas, bar, (20, 690), 18, (170, 170, 170))
        txt.put(canvas, "테스트 fold 클립(학습에 사용 안 함)", (W - 20, 690), 16, (130, 130, 130), anchor="ra")
        wr.write(canvas)
    cap.release()


def pick_clips(m: pd.DataFrame, out: Path) -> list[dict]:
    """데모 클립 선정: fold 0 테스트에서 (센서, 클래스) 조합별로 트랙이 가장 길게 이어진 자체 촬영 클립."""
    wanted = [("IR", "DRONE", "MEDIUM"), ("IR", "BIRD", None), ("V", "DRONE", None), ("V", "HELICOPTER", None),
              ("IR", "AIRPLANE", None)]
    picks = []
    pipe = out / "pipeline"
    tracks = pd.concat([pd.read_json(f, lines=True) for f in pipe.glob("*/fold*/tracks.jsonl")]) if pipe.exists() and \
        list(pipe.glob("*/fold*/tracks.jsonl")) else None
    for s, c, b in wanted:
        cand = m[(m.sensor == s) & (m.cls == c) & (m.source == "own") & (m.fold == 0)]
        if b:
            cand = cand[cand.bin == b] if (cand.bin == b).any() else cand
        if cand.empty:
            continue
        if tracks is not None:   # (DataFrame.clip은 메서드 이름이라 열은 대괄호로 접근)
            t = tracks[tracks["clip"].isin(cand.clip_id)]
            t = t[t["label"] == CLASS_TO_ID[c]]
            if not t.empty:
                t = t.assign(ok=[np.argmax(p) == CLASS_TO_ID[c] for p in t["p_tt"]]).sort_values(["ok", "n_matched"], ascending=False)
                picks.append(cand[cand.clip_id == t.iloc[0]["clip"]].iloc[0].to_dict())
                continue
        picks.append(cand.iloc[0].to_dict())
    return picks


def summary_lines(out: Path) -> list[str]:
    """마지막 화면에 넣을 핵심 수치(결과 파일에서만 가져옴)."""
    p = out / "summary" / "summary.json"
    if not p.exists():
        return []
    S = load_json(p)
    lines = []
    t = S.get("temporal", {})
    tt, vote = t.get("main/transformer"), t.get("main/vote")
    if tt and vote:
        a, b = tt["by_horizon"]["30"]["balanced_acc"], vote["by_horizon"]["30"]["balanced_acc"]
        lines.append(f"3초 관측 식별 균형정확도  Track Transformer {a:.2f}  vs  프레임 투표 {b:.2f}")
        fa, fb = tt["by_horizon"]["30"]["far_at_r90"], vote["by_horizon"]["30"]["far_at_r90"]
        if fa is not None and fb is not None:
            lines.append(f"드론 재현율 90%에서 오경보율  {fa:.2f}  vs  {fb:.2f}")
    f = S.get("forecast", {})
    if "flow_1step" in f and "kalman" in f:
        lines.append(f"1초 앞 예측 에너지 점수  흐름정합(1스텝) {f['flow_1step']['all']['es']:.2f}  vs  칼만 {f['kalman']['all']['es']:.2f}")
    d = S.get("detection", {})
    if d:
        tag, v = next(iter(d.items()))
        lines.append(f"검출 mAP50  {v['map50']:.2f}  ({tag}, {v['n_folds']}-fold)")
    return lines


def render_demo(out: Path, m: pd.DataFrame, device: str = "cpu", dst: Path | None = None, summary: dict | None = None) -> Path:
    summary = summary or {"end_lines": summary_lines(out)}
    dst = dst or out / "demo" / "demo_1min.mp4"
    dst.parent.mkdir(parents=True, exist_ok=True)
    txt = Text()
    clips = pick_clips(m, out)
    # 데모용 소형 모델은 CPU로 충분(장치 혼용 오류 방지)
    prepared = [p for p in (prepare_clip(r, out, "cpu") for r in clips) if p]
    if not prepared:
        log.info("데모: 준비된 클립 없음(검출 캐시·모델 필요)")
        return dst
    wr = Writer(dst)
    title = _card([("대드론 감시 비전 데모", 54, (255, 255, 255)),
                   ("열화상·가시광 영상에서 드론 탐지 → 추적 → 식별 → 움직임 예측", 28, (200, 200, 200))], txt,
                  "Svanström et al. 2021 공개 데이터셋 · 테스트 fold 클립")
    for _ in range(int(3 * FPS)):
        wr.write(title)
    per = max(6.0, (60 - 3 - 5) / len(prepared))
    for P in prepared:
        render_segment(P, wr, txt, seconds=per)
    lines = [("요약", 44, (255, 255, 255))]
    if summary:
        lines += [(s, 26, (210, 210, 210)) for s in summary.get("end_lines", [])]
    end = _card(lines, txt)
    for _ in range(int(5 * FPS)):
        wr.write(end)
    wr.close()
    log.info(f"데모 저장: {dst}")
    return dst
