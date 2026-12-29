"""실행 환경 점검 — 설치 직후 `python check_env.py` 로 확인하세요.

RTX 50 시리즈(Blackwell, sm_120)는 CUDA 12.8 이상으로 빌드된 PyTorch가 필요합니다.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def main() -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    root = Path(__file__).resolve().parent
    if not str(root).isascii():
        print(f"[주의] 프로젝트 경로에 한글/공백 등 비ASCII 문자가 있습니다: {root}\n       OpenCV가 파일을 못 읽을 수 있으니 C:\\cuas_project 같은 영문 경로로 옮기세요.")
        ok = False
    if os.name == "nt" and os.environ.get("PYTHONUTF8") != "1":
        print("[권장] Windows에서는 PowerShell에서  $env:PYTHONUTF8=1  을 먼저 실행하세요(한글 로그·파일 인코딩).")
    try:
        import torch
    except ImportError:
        print("[오류] PyTorch가 없습니다. README의 설치 명령을 먼저 실행하세요.")
        return 1
    print(f"torch {torch.__version__}, CUDA 빌드 {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("[오류] CUDA GPU를 찾지 못했습니다. CPU 전용 torch가 설치된 경우가 많습니다:\n"
              "       pip uninstall -y torch torchvision\n"
              "       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")
        ok = False
    else:
        for i in range(torch.cuda.device_count()):
            cap = torch.cuda.get_device_capability(i)
            mem = torch.cuda.get_device_properties(i).total_memory / 2**30
            print(f"GPU{i}: {torch.cuda.get_device_name(i)}  compute {cap[0]}.{cap[1]}  {mem:.1f} GB")
            arch = f"sm_{cap[0]}{cap[1]}"
            if arch not in torch.cuda.get_arch_list():
                print(f"[오류] 설치된 torch가 {arch}를 지원하지 않습니다(RTX 50 시리즈면 cu128 이상 필요).")
                ok = False
        try:
            x = torch.randn(256, 256, device="cuda")
            (x @ x).sum().item()
            print("GPU 연산 테스트: 통과")
        except Exception as e:  # noqa: BLE001
            print(f"[오류] GPU 연산 실패: {e}")
            ok = False
    for mod in ["ultralytics", "mcos_decoder", "cv2", "einops", "pandas", "openpyxl", "sklearn", "matplotlib", "yaml",
                "transformers", "peft"]:   # transformers·peft: DINOv2 + LoRA(lora 프로필)
        try:
            m = __import__(mod)
            print(f"  {mod:13s} {getattr(m, '__version__', 'ok')}")
        except ImportError:
            print(f"[오류] {mod} 없음 → pip install -r requirements.txt")
            ok = False
    try:
        import clip  # noqa: F401
        print("  clip          ok (YOLOE 제로샷용 토크나이저)")
    except ImportError:
        print("[선택] YOLOE 제로샷 기준선을 돌리려면: pip install git+https://github.com/ultralytics/CLIP.git")
    print(f"  ffmpeg        {'있음' if shutil.which('ffmpeg') else '없음(데모 영상은 OpenCV 코덱으로 저장)'}")
    free = shutil.disk_usage(root).free / 2**30
    print(f"  디스크 여유    {free:.0f} GB (최소 15 GB 권장)")
    print("\n결과:", "준비 완료 — python run_all.py --profile quick --device 0 으로 동작 확인" if ok else "위 [오류]를 먼저 해결하세요")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
