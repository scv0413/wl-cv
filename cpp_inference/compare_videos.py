"""46번 원판 ONNX 실험의 검증 영상 6편을 Python과 C++에서 각각 처음부터 읽는다."""
import argparse
from datetime import datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
import torch

from cpp_inference.compare import infer_frame
from wlcv.config import ROOT, SPLIT, VIDEOS
from wlcv.evaluation.onnx_latency import cpu_session
from wlcv.evaluation.onnx_plate import BOX_TOL, SCORE_TOL, THREADS, WARMUP, compare_boxes

CLIPS = ["a03_sn_f_01", "a05_sn_f_01", "b02_sn_h_02",
         "b03_sn_f_01", "c04_sn_f_01", "c08_sn_f_01"]
STAGES = ["preprocess", "inference", "postprocess", "total"]


def python_video(model, path):
    session = cpu_session(model, THREADS)
    frames = {}
    # 양쪽 모두 VideoCapture에서 받은 BGR부터 잰다. 디코딩은 측정 밖이다.
    video = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, bgr = video.read()
            if not ok:
                break
            if not frames:
                for _ in range(WARMUP):
                    infer_frame(session, bgr)
            frames[len(frames)] = infer_frame(session, bgr)
    finally:
        video.release()
    return frames


def cpp_video(model, path, binary):
    csv = subprocess.check_output([binary, model, path, "--video"], text=True)
    data = pd.read_csv(StringIO(csv))
    frames = {}
    for index, group in data.groupby("frame_index", sort=False):
        # 한 프레임에서 후보가 여러 개여도 시간은 한 번만 센다.
        boxes = group[["x1", "y1", "x2", "y2", "conf"]].dropna(how="all")
        times = group[["pre_ms", "ms", "post_ms", "total_ms"]].iloc[0].to_numpy()
        frames[index] = boxes.to_numpy(dtype=np.float32), times
    return frames


def summary(name, rows):
    frames = rows.groupby(["video_id", "frame_index"])
    counts = rows.groupby("trial")[["n_python", "n_cpp"]].sum()
    return {
        "video_id": name, "frames": frames.ngroups, "timings_per_language": len(rows),
        "n_python_1": counts.at[1, "n_python"], "n_cpp_1": counts.at[1, "n_cpp"],
        "n_python_2": counts.at[2, "n_python"], "n_cpp_2": counts.at[2, "n_cpp"],
        "count_diff_frames": frames.count_diff.any().sum(),
        "exact_frames": frames.exact.all().sum(), "failed_frames": (~frames.passed.all()).sum(),
        "box_max_px": rows.box_max_px.max(), "score_max": rows.score_max.max(),
        "python_mean_ms": rows.python_ms.mean(), "cpp_mean_ms": rows.cpp_ms.mean(),
        "python_p95_ms": rows.python_ms.quantile(.95), "cpp_p95_ms": rows.cpp_ms.quantile(.95),
    }


def stage_summary(rows):
    """각 단계의 P95를 더하지 않고, 전체 시간 열에도 직접 분위수를 적용한다."""
    groups = [("all", rows), ("trial_1", rows[rows.trial == 1]), ("trial_2", rows[rows.trial == 2])]
    groups.extend(rows.groupby("video_id"))
    stats = []
    for name, group in groups:
        for stage in STAGES:
            # 기존 frames.csv의 python_ms와 cpp_ms는 세션 실행 시간으로 유지한다.
            suffix = "ms" if stage == "inference" else f"{stage}_ms"
            py = group[f"python_{suffix}"]
            cpp = group[f"cpp_{suffix}"]
            stats.append({
                "scope": name, "stage": stage, "samples": len(group),
                "python_mean_ms": py.mean(), "cpp_mean_ms": cpp.mean(),
                "mean_saved_ms": py.mean() - cpp.mean(),
                "python_p95_ms": py.quantile(.95), "cpp_p95_ms": cpp.quantile(.95),
            })
    return pd.DataFrame(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "outputs/cpp-build/plate_infer")
    args = parser.parse_args()
    split = pd.read_csv(SPLIT).set_index("video_id").loc[CLIPS]
    sizes = pd.read_csv(ROOT / "data/metadata/videos.csv").set_index("video_id").loc[CLIPS, "frame_count"]
    if (not split.index.is_unique or not sizes.index.is_unique or not split.role.eq("validation").all()
            or split.person_id.nunique() != 6 or sizes.sum() != 687):
        raise ValueError("기존 검증 6명의 영상과 프레임 수를 확인하세요.")
    torch.set_num_threads(THREADS)
    folder = ROOT / "outputs/cpp-parity" / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    (folder / "model.sha256").write_text(sha256(args.model.read_bytes()).hexdigest() + "\n")

    results = []
    for trial in (1, 2):
        for i, name in enumerate(CLIPS):
            path = VIDEOS / f"{name}.mp4"
            # 두 세션을 동시에 돌리지 않는다. 같은 영상의 2차 측정은 실행 순서를 뒤집는다.
            first = "python" if (i + trial) % 2 else "cpp"
            print(f"{trial}차 {name} · {first} 먼저", flush=True)
            if first == "python":
                py = python_video(args.model, path)
                cpp = cpp_video(args.model, path, args.binary.resolve())
            else:
                cpp = cpp_video(args.model, path, args.binary.resolve())
                py = python_video(args.model, path)
            expected = list(range(sizes[name]))
            if list(py) != expected or list(cpp) != expected:
                raise ValueError(f"{name} 프레임 번호 누락 또는 중복")
            for index, (left, py_times) in py.items():
                right, cpp_times = cpp[index]
                if not (np.isfinite(left).all() and np.isfinite(right).all()):
                    raise ValueError(f"{name} {index} 박스 값 오류")
                diff, xy, score = compare_boxes(left, right)
                passed = diff == 0 and xy <= BOX_TOL and score <= SCORE_TOL
                if not len(left) or not len(right):
                    xy = score = np.nan  # 대응 가능한 후보가 없는 경우 오차 집계에서 제외
                results.append((trial, first, name, index, len(left), len(right), xy, score,
                                np.array_equal(left, right), passed, *py_times, *cpp_times))

    detail = pd.DataFrame(results, columns=[
        "trial", "first", "video_id", "frame_index", "n_python", "n_cpp", "box_max_px",
        "score_max", "exact", "passed",
        "python_preprocess_ms", "python_ms", "python_postprocess_ms", "python_total_ms",
        "cpp_preprocess_ms", "cpp_ms", "cpp_postprocess_ms", "cpp_total_ms",
    ])
    detail["count_diff"] = detail.n_python != detail.n_cpp
    detail.to_csv(folder / "frames.csv", index=False)
    # 일치 여부는 두 번 모두 통과한 고유 프레임, 지연은 두 회차 전체 측정값으로 계산한다.
    stats = []
    for name, rows in [*detail.groupby("video_id"), ("all", detail)]:
        stats.append(summary(name, rows))
    report = pd.DataFrame(stats)
    report.to_csv(folder / "summary.csv", index=False)
    print(report.round(6).to_string(index=False))
    stages = stage_summary(detail)
    stages.to_csv(folder / "stages.csv", index=False)
    print(stages[stages.scope == "all"].round(6).to_string(index=False))
    if not detail.passed.all():
        raise SystemExit("허용 오차를 벗어난 프레임이 있습니다. frames.csv를 확인하세요.")


if __name__ == "__main__":
    main()
