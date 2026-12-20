"""원본 열기부터 원판 오버레이 MP4 저장 완료까지 영상 한 편의 시간을 비교한다."""
import argparse
from datetime import datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch

from cpp_inference.compare import infer_frame
from cpp_inference.compare_videos import CLIPS
from wlcv.config import ROOT, SPLIT, VIDEOS
from wlcv.evaluation.onnx_latency import cpu_session
from wlcv.evaluation.onnx_plate import THREADS, WARMUP
from wlcv.runtime.video_writer import FFmpegWriter


def draw_plate(image, index, boxes):
    """직접 검출만 표시한다. C++과 같은 색·좌표 반올림·글자 크기를 쓴다."""
    found = len(boxes) > 0 and boxes[0, 4] >= 0.10
    color = (95, 230, 100) if found else (80, 80, 255)
    label = "NO DIRECT"
    if found:
        x1, y1, x2, y2, conf = map(float, boxes[0])
        cv2.rectangle(image, (round(x1), round(y1)), (round(x2), round(y2)), color, 3)
        center = (round((x1 + x2) / 2), round((y1 + y2) / 2))
        cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 24, 4)
        label = f"DIRECT {conf:.3f}"
    cv2.rectangle(image, (8, 8), (min(460, image.shape[1] - 1), 49), (24, 24, 24), -1)
    cv2.putText(image, f"Frame {index}  Plate {label}", (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    return int(found)


def render_python(model, source, output):
    session = cpu_session(model, THREADS)
    preview = cv2.VideoCapture(str(source))
    ok, first = preview.read()
    preview.release()
    if not ok:
        raise OSError(f"예열 프레임 읽기 실패 {source}")
    for _ in range(WARMUP):
        infer_frame(session, first)

    frames = direct = 0
    decode = detect = draw = write = 0.0
    start = perf_counter()
    video = cv2.VideoCapture(str(source))
    writer = None
    try:
        ok, image = video.read()
        if not ok:
            raise OSError(f"첫 프레임 읽기 실패 {source}")
        fps = round(video.get(cv2.CAP_PROP_FPS), 6)
        writer = FFmpegWriter("ffmpeg", output, fps, (image.shape[1], image.shape[0]))
        opened = perf_counter()
        while ok:
            t0 = perf_counter()
            boxes, _ = infer_frame(session, image)
            t1 = perf_counter()
            direct += draw_plate(image, frames, boxes)
            frames += 1
            t2 = perf_counter()
            writer.write(image)
            t3 = perf_counter()
            ok, image = video.read()
            t4 = perf_counter()
            detect += t1 - t0
            draw += t2 - t1
            write += t3 - t2
            decode += t4 - t3
        closing = perf_counter()
    finally:
        video.release()
        if writer is not None:
            writer.release()  # 파이프 닫기와 FFmpeg 종료 대기를 모두 포함한다.
    end = perf_counter()
    return dict(frames=frames, direct=direct, open_ms=(opened - start) * 1000,
                decode_ms=decode * 1000, detect_ms=detect * 1000, draw_ms=draw * 1000,
                write_ms=write * 1000, finish_ms=(end - closing) * 1000, total_ms=(end - start) * 1000)


def render_cpp(binary, model, source, output):
    stats = subprocess.check_output([binary, model, source, "--save", output], text=True)
    return pd.read_csv(StringIO(stats)).iloc[0].to_dict()


def check_pair(folder, name, info):
    """측정 종료 후 저장한 두 영상을 끝까지 다시 디코딩한다."""
    paths = [folder / f"{name}_{lang}.mp4" for lang in ("python", "cpp")]
    left, right = [cv2.VideoCapture(str(p)) for p in paths]
    count = different = 0
    try:
        for video in (left, right):
            if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - info.fps) > 0.001:
                raise ValueError(f"{name} 출력 열기 또는 FPS 불일치")
        while True:
            ok1, a = left.read()
            ok2, b = right.read()
            if ok1 != ok2:
                raise ValueError(f"{name} 두 MP4의 길이가 다릅니다.")
            if not ok1:
                break
            if a.shape != b.shape or a.shape[:2] != (info.height, info.width):
                raise ValueError(f"{name} 해상도 불일치")
            different += int(not np.array_equal(a, b))
            count += 1
    finally:
        left.release()
        right.release()
    if count != info.frame_count:
        raise ValueError(f"{name} {info.frame_count}장 중 {count}장만 읽었습니다.")
    return dict(frames=count, different_frames=different,
                identical_files=sha256(paths[0].read_bytes()).digest() == sha256(paths[1].read_bytes()).digest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "outputs/cpp-build/plate_infer")
    args = parser.parse_args()
    if not shutil.which("ffmpeg") or not args.binary.is_file():
        parser.error("FFmpeg 설치와 C++ 빌드 상태를 확인하세요.")
    split = pd.read_csv(SPLIT).set_index("video_id").loc[CLIPS]
    meta = pd.read_csv(ROOT / "data/metadata/videos.csv").set_index("video_id").loc[CLIPS]
    if (not split.index.is_unique or not meta.index.is_unique or not split.role.eq("validation").all()
            or split.person_id.nunique() != 6 or meta.frame_count.sum() != 687):
        raise ValueError("검증 6명의 기존 영상 687프레임을 확인하세요.")
    torch.set_num_threads(THREADS)
    folder = ROOT / "outputs/cpp-overlay" / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    (folder / "model.sha256").write_text(sha256(args.model.read_bytes()).hexdigest() + "\n")
    runs = []
    for trial in (1, 2):
        batch = folder / f"trial_{trial}"
        batch.mkdir()
        for i, name in enumerate(CLIPS):
            order = ("python", "cpp") if (trial + i) % 2 else ("cpp", "python")
            source = VIDEOS / meta.at[name, "filename"]
            for lang in order:
                output = batch / f"{name}_{lang}.mp4"
                if lang == "python":
                    stats = render_python(args.model, source, output)
                else:
                    stats = render_cpp(args.binary.resolve(), args.model, source, output)
                if stats["frames"] != meta.at[name, "frame_count"]:
                    raise ValueError(f"{name} 입력 프레임 수 불일치")
                runs.append(dict(trial=trial, first=order[0], video_id=name, lang=lang, **stats))
                print(f"{trial}차 {name} {lang} {stats['total_ms']/1000:.3f}초", flush=True)

    results = pd.DataFrame(runs)
    results[["frames", "direct"]] = results[["frames", "direct"]].astype(int)
    results.to_csv(folder / "runs.csv", index=False)
    pairs = results.pivot(index=["trial", "video_id"], columns="lang", values="total_ms")
    means = pairs.groupby("video_id").mean()
    means.loc["mean_per_video"] = pairs.mean()
    means["saved_ms"] = means.python - means.cpp
    means["saved_pct"] = means.saved_ms / means.python * 100
    means.to_csv(folder / "summary.csv")
    print(means.round(3).to_string(), flush=True)

    checks = []
    for trial, name in pairs.index:
        check = check_pair(folder / f"trial_{trial}", name, meta.loc[name])
        checks.append(dict(trial=trial, video_id=name, **check))
    quality = pd.DataFrame(checks)
    quality.to_csv(folder / "validation.csv", index=False)
    print(quality.to_string(index=False))
    if quality.different_frames.any() or results.groupby(["trial", "video_id"]).direct.nunique().max() > 1:
        raise SystemExit("출력 차이가 있습니다. validation.csv와 runs.csv를 확인하세요.")


if __name__ == "__main__":
    main()
