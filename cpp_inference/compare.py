"""저장소 루트에서 python -m cpp_inference.compare MODEL INPUT [--frame 번호] 실행."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import cv2
import numpy as np
import torch
from ultralytics.data.augment import LetterBox

from wlcv.data.frames import read_rgb
from wlcv.evaluation.onnx_latency import cpu_session
from wlcv.evaluation.onnx_plate import (
    BOX_TOL, SCORE_TOL, THREADS, WARMUP, candidates, compare_boxes,
)


def infer_frame(session, bgr):
    """C++와 같은 시점 네 곳을 찍어 한 프레임의 단계별 시간과 전체 시간을 구한다."""
    start = perf_counter_ns()
    _, _, height, width = session.get_inputs()[0].shape
    # 고정 크기 ONNX에 맞춰 저장소의 LetterBox와 RGB CHW 변환을 사용한다.
    padded = LetterBox(new_shape=(height, width), auto=False)(image=bgr)
    rgb_chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb_chw).unsqueeze(0).float().div_(255)
    feed = {"images": tensor.numpy()}
    outputs = ["output0"]
    prepared = perf_counter_ns()
    raw = session.run(outputs, feed)[0]
    inferred = perf_counter_ns()
    boxes = candidates(raw, (height, width), bgr.shape)[:, :5]
    end = perf_counter_ns()
    times = ((prepared - start) / 1e6, (inferred - prepared) / 1e6,
             (end - inferred) / 1e6, (end - start) / 1e6)
    return boxes, times


def python_inference(model, bgr, runs):
    session = cpu_session(model, THREADS)
    for _ in range(WARMUP):
        infer_frame(session, bgr)
    elapsed = 0
    for _ in range(runs):
        boxes, (_, inference_ms, _, _) = infer_frame(session, bgr)
        elapsed += inference_ms
    return boxes, elapsed / runs


def cpp_inference(args, bgr):
    with TemporaryDirectory() as folder:
        source = args.input
        if not args.independent_decode:
            # 디코더가 달라도 동일한 픽셀에서 출발하도록 임시 무손실 PNG로 전달한다.
            source = Path(folder) / "frame.png"
            if not cv2.imwrite(str(source), bgr):
                raise OSError("비교용 PNG를 쓸 수 없습니다.")
        command = [args.binary.resolve(), args.model, source, str(args.runs)]
        if args.independent_decode and args.frame is not None:
            command.append(str(args.frame))
        output = subprocess.check_output(command, text=True)
    time_line, header, *rows = output.splitlines()
    if not time_line.startswith("mean_ms=") or header != "x1,y1,x2,y2,conf":
        raise ValueError("plate_infer 출력 형식을 확인하세요.")
    boxes = np.array([row.split(",") for row in rows], dtype=np.float32).reshape(-1, 5)
    return boxes, float(time_line.split("=")[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--frame", type=int, help="영상에서 꺼낼 프레임 번호 (첫 장은 0)")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--binary", type=Path, default=Path("outputs/cpp-build/plate_infer"))
    parser.add_argument("--independent-decode", action="store_true", help="C++에서도 원본 파일을 직접 디코딩")
    args = parser.parse_args()
    if args.runs < 1 or (args.frame is not None and args.frame < 0):
        parser.error("반복 횟수는 1 이상, 프레임 번호는 0 이상이어야 합니다.")
    if not args.binary.is_file():
        parser.error(f"{args.binary}를 먼저 빌드하거나 --binary로 지정하세요.")
    if args.frame is None:
        bgr = cv2.imread(str(args.input))
        if bgr is None:
            parser.error("이미지를 읽을 수 없습니다. 영상에는 --frame을 지정하세요.")
    else:
        bgr = cv2.cvtColor(read_rgb(args.input, args.frame), cv2.COLOR_RGB2BGR)

    py, py_ms = python_inference(args.model, bgr, args.runs)
    cpp, cpp_ms = cpp_inference(args, bgr)
    print("각자 원본 디코딩" if args.independent_decode else "동일 픽셀 입력")
    print(f"CPU · {THREADS}스레드 · 예열 {WARMUP}회 제외 · {args.runs}회 평균")
    print(f"Python {py_ms:.3f} ms ({len(py)}개) | C++ {cpp_ms:.3f} ms ({len(cpp)}개)")
    if len(py) != len(cpp):
        raise SystemExit("FAIL · NMS 후 후보 수 불일치")
    if len(py) == 0:
        raise SystemExit("비교 보류 · 양쪽 모두 후보가 없어 좌표 오차를 계산할 수 없습니다.")
    # 순서가 달라도 같은 위치의 후보끼리 일대일로 대응시킨다.
    _, xy, score = compare_boxes(py, cpp)
    print(f"최대 좌표 오차 {xy:.6f} px | 최대 신뢰도 차이 {score:.8f}")
    if not (xy <= BOX_TOL and score <= SCORE_TOL):
        raise SystemExit("FAIL · 허용 오차 초과")
    print(f"PASS · 허용 오차 {BOX_TOL:.2f} px, 신뢰도 {SCORE_TOL}")


if __name__ == "__main__":
    main()
