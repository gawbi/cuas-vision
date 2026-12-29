# 대드론(C-UAS) 감시 비전 — 열화상·가시광 영상의 드론 탐지 → 추적 → 식별 → 움직임 예측

시각지능학습 기말 프로젝트 코드. (코드 버전 2026-10-21b — 로봇개 탑재 실험·분할 방식 대조·시드 반복 추가) 공개 데이터셋(Svanström et al., 2021, CC0)의 650개 클립으로
**검출(YOLO11·RT-DETR) → 추적(칼만·ByteTrack·완충 IoU·대조 학습 임베딩) → 시공간 트랜스포머 식별 →
생성형 궤적 예측(CVAE·GAN·DDPM·흐름정합) → 가상 PTZ 짐벌**까지 한 번에 실행한다.

```
영상 ─► 검출기 ─► 추적기 ─► 트랙 토큰열 ─► Track Transformer ─► 드론/새/항공기/헬기 (+경보)
                    │                         └─► 궤적 예측(생성모델) ─► 짐벌 지향(지연 보상)
         카메라 운동 추정(위상상관) ──┘  ← 팬·틸트 카메라 편향 보정
```

## 1. 설치 (Windows 노트북, RTX 5070 Ti / 4060 기준)

1. 프로젝트 폴더를 **영문 경로**에 둔다. 예: `C:\cuas_project` (한글 경로는 OpenCV가 못 읽는 경우가 있음)
2. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 설치 후 PowerShell에서:
   ```powershell
   conda create -n cuas python=3.12 -y
   conda activate cuas
   $env:PYTHONUTF8=1
   # RTX 50 시리즈(5070 Ti)는 CUDA 12.8 이상 빌드가 필요하다(4060도 같은 명령으로 동작)
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   # (선택) YOLOE 제로샷 기준선용 — Git이 설치돼 있어야 함(https://git-scm.com)
   pip install git+https://github.com/ultralytics/CLIP.git
   python check_env.py
   ```
3. `check_env.py`가 "준비 완료"를 출력하면 끝. GPU를 못 찾으면 CPU용 torch가 깔린 것이므로 안내대로 재설치.

> 전원 어댑터를 꽂고 Windows 절전 모드를 꺼 두면 밤새 학습이 끊기지 않는다. 끊겨도 같은 명령을 다시 실행하면 이어서 진행한다.

## 2. 실행

| 목적 | 명령 | 5070 Ti 예상 시간 |
|---|---|---|
| 동작 확인(24개 클립, 1 epoch) | `python run_all.py --profile quick --device 0` | 10~15분 |
| **본 실험** | `python run_all.py --profile core --device 0` | 약 13~16시간 (2대로 나누면 약 9시간) |
| 추가 절제 실험(선택) | `python run_all.py --profile extended --device 0` | 약 15시간+ |
| GPU 없이(축소판) | `python run_all.py --profile cpu --device cpu` | 수 시간 |

- 처음 실행하면 데이터(약 200 MB)와 사전학습 가중치를 GitHub에서 자동으로 받는다.
- 8 GB GPU(4060)는 `--batch-scale 0.5` 를 붙이면 메모리 부족을 피할 수 있다.
- Windows에서 DataLoader 오류가 나면 `--workers 0`.

### 노트북 2대로 나눠 돌리기(선택, 권장)
검출기 학습을 반으로 나누고, 4060은 이어서 '분할 방식 대조(protocol)' 실험까지 맡는다.
```powershell
# 5070 Ti 노트북
python run_all.py --profile core --device 0 --stages prepare,frames,gt_tracks,det,det_infer --shard 0/2
# 4060 노트북 (같은 코드 폴더 복사본에서) — 두 줄을 차례로
python run_all.py --profile core --device 0 --stages prepare,frames,gt_tracks,det,det_infer --shard 1/2 --batch-scale 0.5
python run_all.py --profile core --device 0 --stages protocol --batch-scale 0.5
```
둘 다 끝나면 4060 쪽 `results/core/det`, `results/core/det_cache`, `results/core/protocol` 폴더를 5070 Ti 쪽 같은 위치에
덮어 복사하고, 5070 Ti에서 `python run_all.py --profile core --device 0` 을 한 번 더 실행한다(끝난 단계는 건너뜀).

### 2-1. 파운데이션 모델 실험(DINOv2 + LoRA) — 기말 프로젝트용, GPU 2~4시간

```bash
pip install -r requirements.txt          # transformers, peft 포함
python run_all.py --profile lora --device 0
python pack_results.py --profile lora    # results_lora.zip 이 생기면 채팅에 올리기
```

- 처음 실행할 때 데이터셋(GitHub)과 DINOv2 가중치(HuggingFace, https://huggingface.co/facebook/dinov2-small)를 자동으로 받는다.
- 단계: prepare → gt_tracks → embed(작은 CNN) → temporal(Track Transformer) → foundation(DINOv2 고정·LoRA) → report.
- 중간에 끊겨도 같은 명령을 다시 실행하면 끝난 부분은 건너뛴다.

## 3. 결과 보내기
```powershell
python pack_results.py --profile core
```
→ 프로젝트 폴더에 `results_core.zip`(수십 MB)이 생긴다. 이 파일을 채팅에 올리면 논문·슬라이드의 수치와 그림을 이 결과로 바꾼다.

## 4. 단계별 설명 (`run_all.py --stages ...`)

| 단계 | 하는 일 | 수업 주차 |
|---|---|---|
| prepare | 다운로드, MATLAB 라벨 해독(다중 객체 지원), 카메라 운동 감사, 5-fold 분할 | – |
| frames | 10프레임마다 1장 추출 + YOLO 라벨 | – |
| gt_tracks | 10Hz 정답 궤적·크롭·밝기 통계 캐시 | – |
| det / det_infer / det_eval | 검출기 미세조정, fold 밖 추론, 클래스·거리·센서별 mAP·F1 | 2–5, 10–11 |
| zeroshot | YOLOE 텍스트 프롬프트 제로샷 기준선 | 15 |
| embed | 대조 손실(SupCon) 외형 임베딩(클래스형·인스턴스형) | 9 |
| temporal | Track Transformer vs 단일 프레임·투표·평균풀링·GRU, 절제 실험 | 10–11 |
| forecast | 등속·칼만·결정론·CVAE·GAN·DDPM·흐름정합 궤적 예측 | 12–14 |
| gimbal | 지연 보상 가상 PTZ 짐벌 시뮬레이션 | 응용 |
| pipeline | 검출→추적→식별 종단 평가(MOTA·IDF1·오경보/분) | 9–11 |
| probes | 지름길 점검(카메라 운동·메타데이터·크기·배경만으로 분류) | 6–8(배경 마스킹) |
| robot | 로봇개 탑재 시나리오: 보행 흔들림·모션 블러를 영상에 입히고 보정 없음·영상·IMU·상보 융합 비교 | 9, 12–15, 응용 |
| protocol | 분할 방식 대조: 클립 무작위 분할로 다시 학습해 누수로 부풀려지는 정도를 잰다 | – |
| report | 요약 JSON·표·그림·LaTeX 숫자 매크로 | – |
| demo | 1분 시연 영상(`results/<profile>/demo/demo_1min.mp4`) | – |

## 5. 폴더 구조
```
cuas/            파이썬 패키지 (data, det, track, embed, temporal, forecast, ptz, probes, zeroshot, report, viz)
configs/         실행 프로필(profiles.yaml)
tests/           단위 테스트 — pytest
docs/devlog.md   실제 개발 중 문제와 해결 기록
results/<프로필>/ 결과(자동 생성)
data/            데이터·가중치(자동 생성, 약 2 GB)
```

## 6. 데이터·라이선스
- 데이터: F. Svanström, F. Alonso-Fernandez, C. Englund, "A dataset for multi-sensor drone detection," *Data in Brief* 39, 2021 (GitHub 배포본 CC0).
- 라벨 해독의 MAT5 바이너리 걷기: `mcos-decoder`(MIT). 다중 박스 칸 처리는 직접 구현(`cuas/data/labels.py`).
- 검출기: Ultralytics(AGPL-3.0). 수업 과제·연구 목적 사용.
- 범위: 감시 센서의 탐지·식별·추적·카메라 지향까지. 무기 조준·요격 기능은 포함하지 않는다.
