# VLM + SAM3 물체 마스킹

실제 로봇(Piper 팔, 카메라 3대)에서 VLA 입력용 물체 마스크를 만들 때 쓰던 코드에서 마스킹 부분만 떼어 냈습니다.
물체 이름 하나를 주면 카메라 화면에서 그 물체 마스크를 만들고, 영상에서는 계속 따라갑니다.

```
물체 이름 ("yellow cube")
   │  VLM: 카메라 이미지를 보고 SAM3가 알아듣는 '겉모습' 검색어 2~3개 생성
   ▼
["small yellow cube", "bright yellow block", ...]
   │  SAM3 검출 (ultralytics): 검색어마다 돌려 confidence 가장 높은 결과 1개
   ▼
마스크 + 박스
   │  SAM3 Tracker (transformers): 그 박스로 추적 시작, 이후 프레임은 검출 없이 추적만
   ▼
프레임별 마스크
```

VLM을 쓰는 이유: SAM3는 "pikachu" 같은 이름보다 "yellow plush toy" 같은 겉모습 묘사를 훨씬 잘 찾습니다.
VLM이 실제 화면을 보고 묘사를 만들어 주니, 비슷한 물체가 여럿 있어도 구분해서 묘사합니다.

| 예시 (SAM3만, `--object "frying pan" --no-vlm`) | 추적 (VLM 검색어 → 검출 → 추적, 60/110/160 프레임) |
|---|---|
| ![](examples/sample_overlay_frying_pan.png) | ![](examples/sample_tracking_bread.png) |

(예시 이미지는 RoboTwin 시뮬레이션 화면입니다. 실제 로봇 화면에서도 같은 코드로 돌렸습니다.)

---

## 파일

| 파일 | 내용 |
|---|---|
| `sam3_pipeline.py` | **마스킹 본체.** `Sam3Pipeline` 클래스 하나에 검출(`detect`, `detect_best`)과 추적(`init_tracking`, `track_frame`)이 다 있음. 모델은 GPU에 한 번만 올리고 카메라별로 추적 세션을 따로 관리. |
| `client.py` | VLM 클라이언트. 마스킹에 쓰는 건 `_generate_single_sam3_query()`(검색어 생성)와 `_generate_single_sam3_query_retry()`(실패한 검색어를 알려주고 다시 생성) **두 함수뿐**입니다. 나머지(작업 분해, 단계 계획 등)는 원래 파이프라인에서 쓰던 것이라 무시해도 됩니다. |
| `prompts.py` | VLM 프롬프트. 검색어 생성은 `SAM3_QUERY_PROMPT`. |
| `schemas.py` | VLM 출력 형식 (`DetectionQuery`: name + query 리스트). `client.py`가 import 하므로 같이 있어야 함. |
| `demo_mask.py` | 바로 돌려보는 예제 (이미지 / 영상). |
| `.env.example` | 설정 견본. `.env`로 복사해서 채움. |

---

## 설치

```bash
# 1) torch 는 자기 CUDA 에 맞게 먼저 (https://pytorch.org)
pip install torch
# 2) 나머지
pip install -r requirements.txt
```

시험한 환경: Python 3.10, RTX 5090, torch 2.10 (CUDA 12.8), ultralytics 8.4.19, transformers 5.3.0.
SAM3는 최근 버전에만 들어 있어서 **ultralytics, transformers 가 오래된 버전이면 import 에서 실패**합니다.

### 모델 받기

SAM3 가중치는 Hugging Face `facebook/sam3`에 있고 **접근 승인이 필요**합니다.
https://huggingface.co/facebook/sam3 에서 승인을 받은 뒤:

```bash
hf auth login                      # (구버전 huggingface_hub 이면 huggingface-cli login)
hf download facebook/sam3 sam3.pt --local-dir weights     # 검출기용, 약 3.4GB
```

추적기는 같은 가중치를 transformers 형식으로 씁니다. `.env`의 `SAM3_TRACKER_MODEL=facebook/sam3` 을 그대로 두면
첫 실행 때 자동으로 받습니다 (약 3.4GB). 미리 받아 두려면:

```bash
hf download facebook/sam3 config.json model.safetensors processor_config.json --local-dir weights/sam3_hf
# 그리고 .env 에 SAM3_TRACKER_MODEL=weights/sam3_hf
```

### 설정

```bash
cp .env.example .env
# .env 에서 VLM_BASE_URL, VLM_MODEL, SAM3_MODEL_PATH 채우기
```

- VLM은 **OpenAI 호환 API**면 아무거나 됩니다. 저희는 vLLM으로 띄운 Gemma-4-31B(NVFP4)를 썼고, 그 전에는 Qwen3.5를 썼습니다.
  이미지를 받을 수 있는 모델이어야 합니다.
- `VLM_MODEL`은 서버에 올라간 이름과 **글자 하나까지 같아야** 합니다. 다르면 404가 납니다. `curl $VLM_BASE_URL/models`로 확인하세요.
- thinking은 기본으로 끕니다 (`VLM_THINKING=off`). 켜면 검색어 하나에 수십 초 걸릴 수 있습니다.
- OpenAI 공식 API처럼 vLLM 전용 인자(`chat_template_kwargs`)를 거부하는 서버면 `VLM_NO_EXTRA_BODY=1`.

---

## 실행

```bash
# 설치 확인 (VLM 없이 SAM3만): examples/ 의 프라이팬이 마젠타로 칠해지면 성공
python demo_mask.py --image examples/sample.png --object "frying pan" --no-vlm

# 이미지 1장 (VLM 이 검색어 생성)
python demo_mask.py --image my_scene.jpg --object "yellow cube"

# 영상: 물체가 처음 잡히는 프레임에서 검출 → 그 뒤로는 추적
python demo_mask.py --video my_scene.mp4 --object "yellow cube" --save-masks

# VLM 없이 검색어를 직접 지정
python demo_mask.py --image my_scene.jpg --object "pikachu" --query "yellow plush toy" "small yellow figurine"
```

결과는 `out/`에 저장됩니다.
- 이미지: `*_overlay.png` (마스크와 박스를 그린 그림), `*_mask.png` (흰색=물체)
- 영상: `*_overlay.mp4`. `--save-masks`를 주면 `out/masks/000000.png`처럼 프레임마다 마스크도 저장합니다.

참고 속도 (RTX 5090, 320×240): VLM 검색어 생성 약 6초(물체당 한 번), SAM3 검출 0.5~0.8초, 추적 약 54ms/프레임.

---

## 자기 코드에서 쓰기

이미지는 전부 **RGB, uint8, (H, W, 3) numpy**입니다. OpenCV로 읽었으면 `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`로 바꿔 넣으세요.

```python
from client import VLMClient
from sam3_pipeline import Sam3Pipeline, draw_overlay

vlm = VLMClient()
pipe = Sam3Pipeline()           # 검출기 + 추적기 GPU 로드 (이미지만 쓸 거면 lazy_tracker=True)

# 1) 검색어: 물체당 한 번. 이미지는 여러 장 줘도 됨 (카메라 여러 대)
dq = vlm._generate_single_sam3_query("yellow cube", [rgb_high], thinking_budget=0)
queries = dq.query              # 예: ['small yellow cube', 'bright yellow block', ...]

# 2) 검출: 검색어마다 돌려서 confidence 최고 1개
best = pipe.detect_best(rgb, queries, conf=0.5)
# best = {"bbox": (x1,y1,x2,y2), "conf": 0.94, "mask": (H,W) 배열, "query": "..."} 또는 None

# 3) 추적: 카메라마다 키를 따로 줌
pipe.init_tracking("high_cube", rgb, best["bbox"])
for rgb in frames:
    r = pipe.track_frame("high_cube", rgb)
    # r = {"bbox", "mask"(bool H,W), "score", "lost", "recovering", "frame_idx"}
    if not r["lost"]:
        vis = draw_overlay(rgb, r["mask"], r["bbox"])
```

### 실제 로봇에서 쓴 방식

- **카메라 3대(위, 옆, 손목) × 물체마다 추적 세션을 따로** 둡니다. 키 예시: `"high_yellow cube"`, `"wrist_white plate"`. 모델은 하나만 올라갑니다.
- 검색어는 시작할 때 **위 카메라 화면 한 장**으로 물체당 한 번만 만들고, 모든 카메라에 같이 씁니다.
- **손목 카메라에서 검출이 실패하면** 손목 화면으로 검색어를 다시 만듭니다. 가까이서 보면 겉모습이 달라서입니다.
- 추적이 아직 시작되지 않은 카메라는 **매 프레임 검출을 다시 시도**합니다. 처음엔 안 보이다가 나중에 들어오는 물체를 잡기 위해서입니다.
- 작업 단계(이동 → 집기 → 놓기)가 바뀌면 손목 카메라 추적을 리셋하고 다시 검출합니다 (이동 단계에서는 옆 카메라도). 팔이 움직이면 그 카메라 화면이 크게 바뀌기 때문입니다. 고정된 위 카메라는 계속 추적합니다.

### 추적기 동작 (sam3_pipeline.py 위쪽 상수)

| 상수 | 값 | 의미 |
|---|---|---|
| `TRACKER_KEEP_FRAMES` | 8 | 메모리에 남기는 프레임 수. 오래 돌려도 GPU 메모리가 늘지 않게 오래된 프레임을 지움 |
| `TRACKER_LOST_THRESHOLD` | 0.0 | 물체 점수(logit)가 이보다 낮으면 '놓침' |
| `TRACKER_LOST_REREGISTER` | 5 | 연속 5프레임 놓치면 복구 시작 |
| `TRACKER_GOOD_BUFFER_SIZE` | 5 | 복구할 때 마지막으로 잘 잡았던 5프레임을 박스 힌트와 함께 다시 넣어 기억을 되살림 (그동안 `recovering=True`) |
| `SAM3_IMGSZ` | 644 | 검출기 입력 크기 |

---

## 주의

- `detect(..., conf=)`: 검출기는 처음 로드할 때 문턱 0.5로 고정됩니다. `conf`는 그 위에서 결과를 한 번 더 거르는 값이라 **0.5보다 낮추면 효과가 없습니다**. 더 낮추려면 `pipe.load_detector(conf=0.3)`으로 다시 로드하세요.
- 검출은 검색어 수만큼 SAM3를 돌립니다. 다만 이미지 특징은 한 번만 뽑아서, 검색어가 3개여도 3배까지 느려지지는 않습니다.
- `client.py`가 VLM에 이미지를 보낼 때 순서대로 `[cam_high]`, `[cam_side]`, `[cam_wrist]` 라벨을 붙입니다. 카메라 구성이 다르면 `_encode_camera_images()`의 `cam_names`를 바꾸세요.
- SAM3 가중치는 Meta의 라이선스 조건을 따릅니다 (HF 모델 페이지 참고).
