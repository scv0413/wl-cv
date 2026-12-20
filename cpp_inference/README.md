# 원판 검출을 C++와 Python에서 비교하기

[기존 Python 원판 추론](../wlcv/evaluation/onnx_plate.py)의 **NMS 후 원판 후보 전체**를 출력한다. C++17, OpenCV, ONNX Runtime CPU를 사용한다. 시간 연결, 화면 경계 필터, CutMix 보완, 수행자 선택은 이 예제의 범위 밖이다.

검증 영상 6편의 687프레임에서 두 구현의 NMS 후 후보 3,220개가 일치했다. 같은 원판 모델로 오버레이 영상을 저장할 때 편당 평균은 Python 3.045초, C++ 2.855초였다. [추론과 단계별 시간](#검증-6명-영상-전체-비교) · [오버레이 저장까지 실측](#원판-검출부터-오버레이-영상-저장까지)

## 현재 Mac에서 바로 실행

모든 명령은 이 폴더의 상위인 저장소 루트에서 실행한다. 처음 받았다면 [빌드와 설치](#빌드와-설치)를 먼저 진행한다. `BASE`는 기존 가상환경과 원본 데이터를 보관한 폴더다. 이 저장소에 모두 있다면 `BASE="$PWD"`로 바꾼다.

```bash
BASE="$HOME/Documents/wl-cv"
PY="$BASE/.venv/bin/python"
MODEL="$BASE/outputs/onnx_plate_parity/20261125-195628-874118/plate.onnx"
export WL_VIDEO_DIR="$BASE/data/raw/videos"
IMAGE="$BASE/outputs/dataset/images/val/a03_sn_f_01_f25.jpg"
VIDEO="$WL_VIDEO_DIR/b02_sn_h_02.mp4"

# C++만 실행. 인수는 모델, 입력, 반복 횟수(기본 100), 영상일 때만 프레임 번호 순이다.
outputs/cpp-build/plate_infer "$MODEL" "$IMAGE"
outputs/cpp-build/plate_infer "$MODEL" "$VIDEO" 100 35

# 두 언어의 결과를 한 번에 비교. 영상 첫 장은 0번이다.
"$PY" -m cpp_inference.compare "$MODEL" "$IMAGE"
"$PY" -m cpp_inference.compare "$MODEL" "$VIDEO" --frame 35
```

C++ 출력 첫 줄은 평균 추론 시간(ms)이고 다음은 신뢰도 내림차순 CSV다. `x1,y1`은 원본의 왼쪽 위, `x2,y2`는 오른쪽 아래 좌표다. 위 영상 35번의 첫 후보는 다음과 같다.

```text
x1,y1,x2,y2,conf
105.951721,464.777313,400.226379,785.10791,0.0601962805
```

`0.0602`가 출력되는 이유는 검출 후보를 남기는 하한이 `0.001`이기 때문이다. 추적에서 쓰는 직접 검출 기준 `0.10`은 이후 단계에 적용한다.

## 비교 결과 읽기

- 기본 모드는 Python에서 한 번 디코딩하고 임시 무손실 PNG로 같은 픽셀을 C++에 전달한다. 종료 시 임시 파일을 삭제한다.
- `--independent-decode`를 추가하면 양쪽에서 원본을 각각 읽는다. 이 모드에서만 결과가 다르면 OpenCV의 FFmpeg 버전, 색 변환, 회전 처리를 먼저 확인한다.
- [저장소의 CPU 설정](../wlcv/evaluation/onnx_latency.py)과 같은 연산 스레드 4개, 순차 실행, 유휴 스핀 끔 조건이다. 같은 한 장을 10회 예열하고 `--runs`회(기본 100) 반복한 **세션 실행 시간만** 평균한다. 모델 로딩, 파일 읽기, 전처리, NMS, 좌표 복원은 제외한다.
- 기존 `compare_boxes`로 좌표가 가까운 박스를 일대일로 짝짓고, 모든 쌍의 네 좌표 중 가장 큰 절대 차이를 구한다. 후보 수가 같고 최대 좌표 오차 ≤ 0.10 px, 최대 신뢰도 차이 ≤ 0.0001이면 통과한다. 양쪽 모두 후보가 없으면 비교를 보류한다.

```bash
"$PY" -m cpp_inference.compare "$MODEL" "$VIDEO" --frame 35 --independent-decode --runs 100
```

Apple M2에서 원본을 각각 읽어 비교한 한 번의 결과다. 두 환경 모두 OpenCV 4.14.0, FFmpeg libavcodec 61.19.101, ONNX Runtime 1.32.0을 사용했다.

| 입력 | 양쪽 후보 수 | 최대 좌표 오차 | 최대 신뢰도 차이 | Python 평균 | C++ 평균 |
| --- | ---: | ---: | ---: | ---: | ---: |
| a03 JPG 25번 | 3 | 0 px | 0 | 19.114 ms | 18.401 ms |
| b02 MP4 35번 | 4 | 0 px | 0 | 18.281 ms | 18.282 ms |

두 장에서 구현 차이를 점검한 값이다. 검출 정확도는 수동 정답과 별도로 비교해야 하며, 이 측정만으로 언어별 속도 우위를 판단할 수 없다.

## 검증 6명 영상 전체 비교

위에서 설정한 `PY`, `MODEL`과 다시 빌드한 실행 파일을 사용한다.

```bash
"$PY" -m cpp_inference.compare_videos "$MODEL"
```

[기존 원판 ONNX 검증](../docs/onnx_plate_parity.md)과 같은 6편을 각 언어가 독립적으로 디코딩한다. 영상마다 첫 장으로 10회 예열한 뒤 첫 장부터 끝까지 한 장당 한 번씩 측정한다. 영상별로 먼저 실행할 언어를 번갈아 정하고 2차에는 순서를 뒤집는다.

현재 비교 명령은 전처리부터 후처리까지 함께 예열하고 다음 네 구간을 기록한다.

| 측정 구간 | 시작과 끝 |
| --- | --- |
| 전처리 | 디코딩한 BGR → 레터박스, RGB 변환, 채널 순서 변경, 정규화, 입력 텐서 준비 |
| 추론 | ONNX Runtime 세션 호출 → FP32 원시 출력 |
| 후처리 | 원시 출력 → 신뢰도 필터, NMS, 원본 좌표 복원 및 경계 제한 |
| 전체 | 전처리 시작 → 후처리 종료 |

전체 시간은 각 프레임의 시작과 종료 시각 차이로 구하고 그 분포에서 P95를 계산한다. 모델 로딩, MP4 디코딩, CSV 출력, 시간 연결, 자세 추정과 오버레이 저장은 제외한다.

### 전처리부터 원본 좌표 복원까지 측정한 결과

Apple M2에서 같은 FP32 원판 모델을 ONNX Runtime CPU 4스레드로 실행했다. 두 회차 모두 687프레임에서 NMS 후 후보 3,220개의 개수, 순서, 좌표, 신뢰도가 일치했다. 프레임당 시간 단위는 ms다.

| 단계 | Python 평균 | C++ 평균 | Python P95 | C++ P95 |
| --- | ---: | ---: | ---: | ---: |
| 전처리 | 0.7352 | 0.4188 | 0.9362 | 0.5615 |
| 추론 | 18.2159 | 18.1230 | 19.1671 | 19.1852 |
| 후처리 | 0.4366 | 0.0033 | 0.7408 | 0.0048 |
| **전체** | **19.3877** | **18.5451** | **20.3796** | **19.6085** |

전체 평균은 1차 4.34%, 2차 4.35% 단축됐다. 두 회차를 합친 평균 차이 0.843 ms 중 후처리가 0.433 ms, 전처리가 0.316 ms를 차지했다. 순수 추론 P95는 C++이 0.018 ms 길었다.

Python은 Ultralytics의 범용 후처리와 PyTorch 텐서 연산을 사용한다. C++은 원판 한 클래스에 맞춰 원시 출력에서 신뢰도 기준을 넘는 후보만 모아 NMS를 수행한다. 전처리에서도 C++은 BGR 분리, 채널 순서 변경, 정규화를 한 루프에서 처리한다. 이 측정은 두 구현을 비교한 결과로, 각 연산을 따로 바꿔 효과를 분리하지는 않았다.

### 이전 실험에서 세션 실행만 측정한 결과

Apple M2 CPU에서 같은 FP32 모델과 위의 4스레드 설정으로 두 번 실행했다. **두 회차 모두 687/687프레임에서 NMS 후 후보 3,220개의 순서, 네 좌표, 신뢰도가 모두 일치**했다. 프레임별 후보 수도 기존 ONNX 검증 기록과 일치했다. 최대 좌표 차이는 0 px, 최대 신뢰도 차이는 0이었다.

| 회차 | Python 평균 | C++ 평균 | Python P95 | C++ P95 |
| --- | ---: | ---: | ---: | ---: |
| 1차 | 19.388 ms | 18.556 ms | 22.464 ms | 19.752 ms |
| 2차 | 18.592 ms | 18.724 ms | 19.770 ms | 19.844 ms |
| 전체 | 18.990 ms | 18.640 ms | 20.714 ms | 19.804 ms |

P95는 측정값의 95%가 해당 시간 이하라는 뜻이다. 1차 b03 영상의 Python P95는 35.620 ms였고 2차에는 20.251 ms였다. 전체 집계에는 두 회차를 모두 포함했다. 2차에는 평균과 P95 모두 Python이 조금 빨랐으므로 C++ 전환의 일관된 속도 이득은 확인하지 못했다. 이 결과는 세션 실행 시간과 검출 출력의 일치 여부에 한정된다.

### 결과 파일

현재 비교 명령의 결과는 `outputs/cpp-parity/실행시각/`에 저장된다.

- `stages.csv`의 `all`은 전체 프레임, `trial_1`과 `trial_2`는 회차별 집계다. 영상별 행도 포함한다. `mean_saved_ms`는 Python 평균에서 C++ 평균을 뺀 값이다.
- `frames.csv`에서 영상·프레임·회차별 후보 수, 최대 오차와 처리 시간을 확인한다. 기존 `python_ms`, `cpp_ms`는 추론, `python_total_ms`, `cpp_total_ms`는 전체 시간이다. `exact`는 순서까지 포함한 FP32 값 일치, `passed`는 일대일 대응 후 허용 오차 통과를 뜻한다.
- `summary.csv`의 `all` 행에서 두 번 모두 일치한 프레임 수와 추론 시간을 확인한다. 고유 프레임은 687장이고 언어별 측정값은 1,374개다.
- `model.sha256`은 실험에 쓴 ONNX 파일의 식별값이다. 값이 다른 프레임은 위의 한 장 비교 명령을 사용해 디코딩과 추론을 나눠 확인할 수 있다.

영상 한 편의 C++ 후보 전체를 따로 보려면 `outputs/cpp-build/plate_infer "$MODEL" "$VIDEO" --video`를 실행한다. 후보가 여러 개면 같은 프레임의 추론 시간이 반복 표시된다. 후보가 없는 프레임은 박스와 신뢰도 열만 비워 둔다.

기록된 결과표 · [세션 추론 및 박스 비교](results/inference.csv) · [단계별 시간](results/stages.csv)

## 원판 검출부터 오버레이 영상 저장까지

전처리와 후처리에서 줄어든 시간이 실제 영상 저장까지 이어지는지 확인했다. macOS 또는 Linux에서 `libx264`를 지원하는 FFmpeg가 필요하다.

```bash
# 한 편만 C++로 저장. 기존 파일을 덮어쓰지 않으므로 새 경로를 지정한다.
outputs/cpp-build/plate_infer "$MODEL" "$VIDEO" --save outputs/plate_demo.mp4

# 6편을 두 언어로 두 번씩 처리하고 영상별 시간과 출력 일치 여부를 기록한다.
"$PY" -m cpp_inference.compare_overlay "$MODEL"
```

첫 장으로 10회 예열한 뒤 영상을 다시 열기 직전부터 FFmpeg가 종료할 때까지 벽시계 시간으로 잰다. 모델 로딩, 예열, 저장 후 재검사는 제외한다. 첫 회차에는 영상마다 먼저 실행할 언어를 교대로 정하고, 두 번째 회차에는 순서를 뒤집는다.

원판 검출은 위와 동일하다. NMS 후 가장 높은 신뢰도가 0.10 이상이면 원본에 박스·중심·신뢰도와 프레임 번호를 표시한다. 기준에 못 미치면 `NO DIRECT`로 표시한다. 시간 연결이나 보조 모델이 복구할 수 있는 장면도 포함되므로 이 표시를 실제 미탐 수로 해석할 수 없다. 양쪽 모두 원본 해상도와 영상별 평균 FPS, H.264 `libx264`의 `veryfast`, `yuv420p`, `+faststart`를 사용하며 오디오는 제외한다.

### Apple M2에서의 영상별 실측

같은 ONNX Runtime 1.32.0 CPU 4스레드와 FFmpeg 8.1.2를 사용했다. 값은 영상별 두 회차의 평균이며, 편당 단축률은 전체 평균의 차이를 Python 평균으로 나눴다.

| 검증 영상 | 프레임 | Python | C++ | 단축률 |
| --- | ---: | ---: | ---: | ---: |
| a03 | 122 | 3.058초 | 2.842초 | 7.07% |
| a05 | 88 | 1.889초 | 1.818초 | 3.76% |
| b02 | 116 | 2.817초 | 2.718초 | 3.51% |
| b03 | 131 | 3.892초 | 3.539초 | 9.07% |
| c04 | 116 | 3.328초 | 3.126초 | 6.06% |
| c08 | 114 | 3.285초 | 3.087초 | 6.01% |
| **편당 평균** | | **3.045초** | **2.855초** | **6.23%** |

두 회차의 12쌍 모두 C++이 빨랐다. 회차마다 양쪽 모두 687장 중 662장에 직접 검출을 표시했다. 저장한 24개 MP4를 다시 읽어 원본 프레임 수·해상도·FPS를 확인했다. 각 쌍의 디코딩된 픽셀과 파일 SHA-256도 일치했다.

평균 189.7 ms 차이 중 검출 단계(전처리부터 좌표 복원까지)가 129.0 ms, FFmpeg로 프레임을 넘기는 구간이 44.5 ms였다. Python은 기존 `FFmpegWriter`가 `image.tobytes()`로 픽셀을 복사하고 C++은 연속 메모리를 파이프에 직접 쓴다. 파이프 대기 시간도 섞여 있어 복사만의 효과는 분리하지 못했다. 그리기 자체는 Python 29.0 ms, C++ 29.6 ms로 비슷했다.

[영상별 평균](results/overlay_summary.csv) · [24회 실행 시간](results/overlay_runs.csv) · [출력 검수 12쌍](results/overlay_validation.csv)

결과는 `outputs/cpp-overlay/실행시각/`에 저장한다.

- `summary.csv`는 영상별 2회 평균과 6편의 편당 평균이다. `runs.csv`에는 회차별 실측값을 ms로 남긴다.
- `open_ms`는 첫 장 디코딩과 인코더 시작, `decode_ms`는 다음 프레임 읽기, `detect_ms`는 전처리·추론·후처리, `draw_ms`는 오버레이, `write_ms`는 프레임 전송과 대기, `finish_ms`는 디코더 해제와 인코더 종료 대기다. 인코딩은 검출과 병행되므로 `write_ms`만으로 인코더 연산량을 판단할 수 없다.
- `trial_1/`, `trial_2/`에는 출력 영상이 들어 있다. `validation.csv`는 저장한 두 영상을 끝까지 다시 읽은 프레임 수와 픽셀이 다른 장수, 파일 해시 일치 여부다.

## 빌드와 설치

**현재 작업 폴더에서 코드를 바꾼 경우** 로컬에 준비한 빌드 도구를 사용한다.

```bash
export PATH="$PWD/outputs/cpp-deps/tools/cmake/data/bin:$PWD/outputs/cpp-deps/tools/bin:$PATH"
cmake -S cpp_inference -B outputs/cpp-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR="$PWD/outputs/cpp-deps/opencv/lib/cmake/opencv4" \
  -DONNXRUNTIME_ROOT="$PWD/outputs/cpp-deps/ort"
cmake --build outputs/cpp-build --parallel 4
```

**새 macOS 환경**에서는 Xcode 명령줄 도구와 Homebrew가 필요하다. `xcode-select --install`은 명령줄 도구가 없을 때만 실행한다. Python용 `opencv-python`과 C++용 OpenCV는 별도로 설치한다.

```bash
brew install cmake opencv onnxruntime ffmpeg
cmake -S cpp_inference -B outputs/cpp-build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix opencv)" \
  -DONNXRUNTIME_ROOT="$(brew --prefix onnxruntime)"
cmake --build outputs/cpp-build --parallel 4
```

`OpenCV_DIR`은 `OpenCVConfig.cmake`가 있는 폴더, `ONNXRUNTIME_ROOT`는 `include`와 `lib`를 포함하는 SDK 폴더다. 설치 구조가 다르면 `-DONNXRUNTIME_INCLUDE_DIR=...`와 `-DONNXRUNTIME_LIBRARY=/경로/libonnxruntime.dylib`로 직접 지정할 수 있다. 다른 빌드 폴더를 사용했다면 비교 명령에 `--binary 경로/plate_infer`를 붙인다.

Python 비교까지 실행할 때는 프로젝트의 Python 3.12 환경을 사용한다. 새로 준비할 경우 아래는 `uv` 기준이며, 가능한 한 C++와 Python의 OpenCV·ONNX Runtime 버전을 맞춘다.

```bash
uv venv --python 3.12 .venv
PY=".venv/bin/python"
uv pip install --python "$PY" -e . "opencv-python==4.14.0.94" \
  "ultralytics==8.4.202" "onnx==1.23.2" "onnxruntime==1.32.0" scipy
```

영상, 모델, 빌드 산출물은 Git에 포함되지 않는다. `MODEL`은 [46번 노트북](../notebooks/experiments/46_onnx_plate_parity.ipynb) 또는 `export_graph`로 만든 `plate.onnx` 경로로 설정한다. 다른 프로젝트 경로를 쓴다면 위 `IMAGE`와 `VIDEO`도 실제 파일 경로로 바꾼다.

## 코드에서 확인할 세 단계

1. **`preprocess`** — `min(384 / 원본 너비, 640 / 원본 높이)`로 배율을 정하고, 각 변을 Python과 같은 반올림으로 정수화한다. OpenCV 선형 보간 후 빈 곳을 114로 채운다. 홀수 여백의 한 픽셀은 오른쪽이나 아래쪽에 둔다. BGR 픽셀을 R·G·B 순서로 분리하고 `255.0f`로 나눈다.
2. **`session.Run`** — 입력 `images`는 FP32 `[1, 3, 640, 384]`, 출력 `output0`은 FP32 `[1, 5, 5040]`이다. 이 고정형 모델에 맞춰 레터박스 크기를 고정한다. 기존 검증 영상에서는 Python `predictor.preprocess`와 같은 크기다. 다른 종횡비에서는 자동 패딩을 쓰는 PyTorch 입력 크기와 다를 수 있다.
3. **`postprocess`** — `conf > 0.001`인 후보를 중심·너비·높이에서 두 모서리 좌표로 바꾼다. 원본 좌표로 옮기기 전에 IoU가 0.70을 넘는 중복 박스를 제거하고 최대 300개를 남긴다. `x = (x - left) / (리사이즈 너비 / 원본 너비)`로 복원한다. y에는 위쪽 여백과 실제 높이 비율을 쓴다. 마지막으로 원본 너비·높이 범위를 벗어난 값만 잘라낸다.
