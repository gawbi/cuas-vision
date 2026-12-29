"""핵심 단위 테스트 — `pytest -q tests` 로 실행.

데이터가 준비된 뒤(prepare 단계 이후)에만 의미가 있는 테스트는 데이터가 없으면 건너뛴다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from cuas.common import CACHE_DIR, RAW_DIR

HAS_DATA = (CACHE_DIR / "manifest.csv").exists()


# --- 지표 ---------------------------------------------------------------
def test_ap_perfect_and_one_false_positive():
    from cuas.det.evaluate import average_precision

    gt = np.array([[10, 10, 20, 20, 0]], np.float32)
    perfect = [{"gt": gt, "box": gt[:, :4], "conf": np.array([0.9]), "cls": np.array([0])}]
    assert average_precision(perfect, 0)["ap"][0] == pytest.approx(1.0, abs=1e-6)
    # 더 높은 점수의 오검출이 하나 있으면 정밀도 0.5에서 재현율 1 → AP50 ≈ 0.5
    fp = [{"gt": gt, "box": np.array([[100, 100, 20, 20], [10, 10, 20, 20]], np.float32),
           "conf": np.array([0.95, 0.9]), "cls": np.array([0, 0])}]
    assert average_precision(fp, 0)["ap"][0] == pytest.approx(0.5, abs=0.02)


def test_iou_matrix():
    from cuas.det.evaluate import iou_matrix

    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[5, 0, 10, 10], [20, 20, 5, 5]], np.float32)
    iou = iou_matrix(a, b)
    assert iou[0, 0] == pytest.approx(50 / 150)
    assert iou[0, 1] == 0


def test_forecast_metrics_zero_error():
    from cuas.forecast.metrics import sample_metrics

    gt = np.random.randn(5, 10, 2).astype(np.float32)
    s = np.repeat(gt[:, None], 20, 1)
    r = sample_metrics(s, gt)
    assert np.allclose(r["ade"], 0, atol=1e-5) and np.allclose(r["min_fde"], 0, atol=1e-5) and np.allclose(r["es"], 0, atol=1e-5)


def test_kalman_cv_extrapolates_line():
    from cuas.forecast.baselines import kalman_cv

    t = np.arange(10, dtype=float)
    past = np.zeros((1, 10, 8)); past[0, :, 0] = t - 9  # x가 스텝마다 +1, 마지막이 원점
    pred = kalman_cv(past, q=1e-4, r=1e-4)
    assert pred[0, :, 0] == pytest.approx(np.arange(1, 11), rel=0.05)


# --- 모델 ---------------------------------------------------------------
@pytest.mark.parametrize("name", ["frame", "meanpool", "gru", "transformer"])
def test_temporal_models_are_causal(name):
    from cuas.temporal.features import FEAT_DIM
    from cuas.temporal.models import MODELS

    torch.manual_seed(0)
    m = MODELS[name](FEAT_DIM, 4).eval()
    x = torch.randn(2, 20, FEAT_DIM)
    v = torch.ones(2, 20, dtype=torch.bool)
    x2 = x.clone(); x2[:, 12:] = torch.randn_like(x2[:, 12:])
    with torch.no_grad():
        assert torch.allclose(m(x, v)[:, :12], m(x2, v)[:, :12], atol=1e-5)


@pytest.mark.parametrize("name", ["det", "cvae", "gan", "ddpm", "flow"])
def test_forecasters_shapes(name):
    from cuas.forecast.data import IN_DIM, OBS, PRED
    from cuas.forecast.models import FORECASTERS

    m = FORECASTERS[name]()
    past, fut = torch.randn(4, OBS, IN_DIM), torch.randn(4, PRED, 2)
    assert torch.isfinite(m.loss(past, fut))
    m.eval()
    assert m.sample(past, 3).shape == (4, 3, PRED, 2)


def test_supcon_loss_prefers_aligned():
    from cuas.embed.model import supcon_loss

    z = torch.nn.functional.normalize(torch.tensor([[1., 0], [1, 0.01], [0, 1], [0.01, 1]]), dim=1)
    g = torch.tensor([0, 0, 1, 1])
    assert supcon_loss(z, g) < supcon_loss(z, torch.tensor([0, 1, 0, 1]))


def test_phase_correlation_sign():
    import cv2

    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.random((128, 160)).astype(np.float32), (0, 0), 3)
    img2 = cv2.warpAffine(img, np.float32([[1, 0, 3], [0, 1, -2]]), (160, 128), borderMode=cv2.BORDER_REFLECT)
    (dx, dy), _ = cv2.phaseCorrelate(img, img2, cv2.createHanningWindow((160, 128), cv2.CV_32F))
    assert dx == pytest.approx(3, abs=0.3) and dy == pytest.approx(-2, abs=0.3)  # 내용 이동량(+) 규약


# --- 데이터(준비 후) -----------------------------------------------------
@pytest.mark.skipif(not HAS_DATA, reason="prepare 단계 이후 실행")
def test_labels_align_with_video():
    m = pd.read_csv(CACHE_DIR / "manifest.csv", keep_default_na=False)
    assert (m.label_offset == 0).all(), "라벨 프레임 수와 영상 프레임 수가 달라진 클립이 있음"
    assert m.n_video_frames.sum() == 203328      # 데이터셋 README의 전체 주석 프레임 수


@pytest.mark.skipif(not HAS_DATA, reason="prepare 단계 이후 실행")
def test_multi_box_cells_are_decoded():
    from cuas.data.labels import decode_label_file

    if not (RAW_DIR / "Video_V" / "V_BIRD_005_LABELS.mat").exists():
        pytest.skip("원본 없음")
    lab = decode_label_file(RAW_DIR / "Video_V" / "V_BIRD_005_LABELS.mat", 640, 512)
    assert max(len(f) for f in lab["frames"]) == 7   # 새 떼 최대 7마리


@pytest.mark.skipif(not HAS_DATA, reason="prepare 단계 이후 실행")
def test_split_has_no_group_leak():
    from cuas.data.splits import check_no_leak

    m = pd.read_csv(CACHE_DIR / "manifest.csv", keep_default_na=False)
    check_no_leak(m)
    assert set(m.fold.unique()) == {0, 1, 2, 3, 4}


def test_gait_homography_and_box_warp():
    """흔들림 0이면 항등, 회전 호모그래피로 옮긴 점을 역변환하면 제자리."""
    from cuas.robot.gait import camera_K, homography, warp_boxes, warp_points

    K = camera_K(320, 256)
    assert np.allclose(homography(np.zeros(3), K), np.eye(3))
    H = homography(np.deg2rad([1.0, -0.5, 0.8]), K)
    p = np.array([[10.0, 20.0], [160.0, 128.0], [300.0, 240.0]])
    assert np.allclose(warp_points(np.linalg.inv(H), warp_points(H, p)), p, atol=1e-6)
    # 피치 1° ≈ 화면 세로 f·tan(1°) 픽셀 이동(24° 화각, 320px → 약 13px)
    d = warp_points(homography(np.deg2rad([1.0, 0, 0]), K), p[1:2])[0] - p[1]
    assert abs(abs(d[1]) - K[0, 0] * np.tan(np.deg2rad(1.0))) < 0.05 and abs(d[0]) < 1e-6
    b, keep = warp_boxes(np.eye(3), np.array([[5, 5, 10, 8], [400, 400, 5, 5]]), 320, 256)
    assert keep.tolist() == [True, False] and np.allclose(b[0], [5, 5, 10, 8])


def test_gyro_integration_without_errors_matches_truth():
    """잡음·바이어스·동기 오차가 없으면 자이로 적분 자세 = 실제 자세."""
    from dataclasses import replace

    from cuas.robot.gait import GaitConfig, GaitShake, Gyro

    cfg = replace(GaitConfig(), gyro_noise_dps=0.0, gyro_bias_dps=0.0, sync_ms=0.0, jitter_ratio=0.0)
    sh = GaitShake(1.0, 3.0, np.random.default_rng(0), cfg)
    gy = Gyro(sh, 3.0, np.random.default_rng(1))
    t = np.linspace(0, 3, 50)
    assert np.abs(gy.angles(t) - sh.angles(t)).max() < np.deg2rad(0.02)


def test_complementary_filter_passes_slow_image_and_fast_imu():
    """상보 필터: 영상의 느린 성분 + IMU의 빠른 성분 — IMU가 상수 표류만 있으면 영상 값으로 수렴."""
    from cuas.robot.experiment import _complementary
    from cuas.robot.gait import translation

    n = 300
    true = np.stack([np.linspace(0, 30, n), np.zeros(n)], 1)          # 느린 실제 이동(픽셀)
    imu = np.stack([translation(*(x + [5.0 + 0.1 * i, 0.0])) for i, x in enumerate(true)])  # 바이어스 표류
    fused = _complementary(imu, true, np.array([160.0, 128.0]), tau=1.0)
    err_end = np.abs(fused[-1][:2, 2] - true[-1]).max()
    assert err_end < np.abs(imu[-1][:2, 2] - true[-1]).max() / 3


def test_random_split_is_leaky_but_valid():
    from cuas.data.splits import neighbor_leak, random_split_manifest

    rng = np.random.default_rng(0)
    m = pd.DataFrame({"clip_id": [f"c{i}" for i in range(200)], "sensor": ["IR"] * 200,
                      "cls": rng.choice(["DRONE", "BIRD"], 200), "bin": rng.choice(["CLOSE", "DISTANT"], 200),
                      "number": np.arange(200)})
    r = random_split_manifest(m)
    assert set(r.fold) == {0, 1, 2, 3, 4}
    for k in range(5):
        assert not ((r.fold == k) & (r[f"val_of_{k}"] == 1)).any()
    assert neighbor_leak(r)["frac_test_clips_with_neighbor_in_train"] > 0.5


def test_foundation_lora_trains_only_adapters_and_head():
    """DINOv2+LoRA 인코더: 출력은 128차원 단위벡터, 학습 파라미터는 LoRA 어댑터와 투영 머리뿐."""
    pytest.importorskip("transformers"); pytest.importorskip("peft")
    from cuas.embed.foundation import TINY, FoundationEmbed

    torch.manual_seed(0)
    x = torch.rand(4, 3, 32, 32)
    for mode in ("frozen", "lora"):
        net = FoundationEmbed(TINY, mode, img=112)
        z = net(x)
        assert z.shape == (4, 128) and torch.allclose(z.norm(dim=1), torch.ones(4), atol=1e-4)
        pc = net.param_counts()
        assert pc["trainable"] < pc["total"]
        names = [n for n, p in net.named_parameters() if p.requires_grad]
        assert all(n.startswith("head.") or "lora_" in n for n in names)
        assert (pc["lora"] > 0) == (mode == "lora")
        state = net.trainable_state()                     # 저장은 학습한 가중치만
        assert set(state) == set(names)

