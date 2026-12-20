#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <sstream>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#ifndef _WIN32
#include "video_writer.hpp"
#endif

// wlcv/evaluation/onnx_plate.py에서 내보낸 단일 클래스 FP32 그래프 전용.
constexpr int H = 640, W = 384, N = 5040;
constexpr int warmup = 10;
const std::vector<int64_t> input_shape{1, 3, H, W};
const std::vector<int64_t> output_shape{1, 5, N};

struct Box {
    float x1, y1, x2, y2, conf;
};

struct Letterbox {
    int left, top;
    float gain_x, gain_y;
};

// const cv::Mat&는 원본을 복사하지 않고 읽기만 하는 참조다.
// pixels는 &로 받아서 호출한 쪽이 준비한 배열에 값을 채운다.
Letterbox preprocess(const cv::Mat& bgr, std::vector<float>& pixels) {
    const double scale = std::min(double(W) / bgr.cols, double(H) / bgr.rows);
    // Python round처럼 .5에서 가까운 짝수를 선택한다 (기본 반올림 모드).
    const int w = std::max(1, int(std::nearbyint(bgr.cols * scale)));
    const int h = std::max(1, int(std::nearbyint(bgr.rows * scale)));
    // 홀수 여백은 오른쪽/아래쪽에 한 픽셀 더 준다. round(여백 / 2 - 0.1)과 같다.
    const int left = (W - w) / 2, top = (H - h) / 2;
    cv::Mat resized, padded;
    cv::resize(bgr, resized, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(resized, padded, top, H - h - top, left, W - w - left,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    // cv::Mat은 한 행 안에 BGR, BGR, ... 순으로 픽셀을 저장한다.
    // ptr(y)는 행 사이에 빈 공간이 있어도 y번째 행의 시작 주소를 알려준다.
    // float*는 실수가 저장된 주소다. 주소에 H*W를 더하면 다음 색상 평면으로 간다.
    float* red = pixels.data();
    float* green = red + H * W;
    float* blue = green + H * W;
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* row = padded.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            const int i = y * W + x;
            red[i]   = row[x][2] / 255.0f;
            green[i] = row[x][1] / 255.0f;
            blue[i]  = row[x][0] / 255.0f;
        }
    }
    // scale_boxes는 반올림된 실제 너비와 높이로 두 배율을 다시 계산한다.
    return {left, top, float(w) / bgr.cols, float(h) / bgr.rows};
}

float iou(const Box& a, const Box& b) {
    const float w = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float h = std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return w * h / (area_a + area_b - w * h);
}

std::vector<Box> postprocess(const float* raw, const Letterbox& pad, cv::Size original) {
    // [1, 5, 5040]은 cx 5040개, cy 5040개, 너비, 높이, 신뢰도 순서다.
    // 단일 클래스 점수가 이미 확률로 나와 별도로 sigmoid를 적용하지 않는다.
    // std::vector는 길이가 바뀌는 배열이다. push_back으로 통과한 후보만 추가한다.
    std::vector<Box> boxes;
    for (int i = 0; i < N; ++i) {
        const float score = raw[4 * N + i];
        if (score <= 0.001f) continue;
        const float cx = raw[i], cy = raw[N + i];
        const float dx = raw[2 * N + i] / 2, dy = raw[3 * N + i] / 2;
        boxes.push_back({cx - dx, cy - dy, cx + dx, cy + dy, score});
    }

    // NMS는 신뢰도가 높은 박스부터 남긴다. 이미 남긴 박스와 IoU가 0.70을
    // 넘으면 같은 원판을 중복 검출했다고 본다. 원본 좌표 복원은 그 다음이다.
    std::stable_sort(boxes.begin(), boxes.end(),
                     [](const Box& a, const Box& b) { return a.conf > b.conf; });
    std::vector<Box> kept;
    for (const Box& box : boxes) {
        bool overlap = false;
        for (const Box& higher : kept) {
            if (iou(box, higher) > 0.70f) {
                overlap = true;
                break;
            }
        }
        if (!overlap) kept.push_back(box);
        if (kept.size() == 300) break;
    }

    for (Box& b : kept) {  // &로 원소 자체를 수정해야 벡터에도 변경이 남는다.
        b.x1 = std::clamp((b.x1 - pad.left) / pad.gain_x, 0.f, float(original.width));
        b.y1 = std::clamp((b.y1 - pad.top) / pad.gain_y, 0.f, float(original.height));
        b.x2 = std::clamp((b.x2 - pad.left) / pad.gain_x, 0.f, float(original.width));
        b.y2 = std::clamp((b.y2 - pad.top) / pad.gain_y, 0.f, float(original.height));
    }
    return kept;
}

cv::Mat read_frame(const char* path, int index) {
    if (index < 0) return cv::imread(path, cv::IMREAD_COLOR);
    cv::VideoCapture video(path);
    cv::Mat frame;
    for (int i = 0; i <= index; ++i) {
        if (!video.read(frame)) throw std::runtime_error("지정한 영상 프레임을 읽을 수 없습니다.");
    }
    return frame;
}

struct Result {
    std::vector<Box> boxes;
    double pre_ms, inference_ms, post_ms, total_ms;
};

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

Result infer(Ort::Session& session, const cv::Mat& bgr) {
    const auto start = Clock::now();  // 이미 디코딩한 BGR 한 장에서 시작
    // (1, 3, H, W) = 이미지 1장, RGB 3채널, 높이, 너비. 텐서는 pixels의 메모리를
    // 빌려 쓰므로 마지막 Run이 끝날 때까지 벡터를 지우거나 크기를 바꾸면 안 된다.
    std::vector<float> pixels(3 * H * W);
    const Letterbox pad = preprocess(bgr, pixels);
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, pixels.data(), pixels.size(),
                                                  input_shape.data(), input_shape.size());
    const char* inputs[] = {"images"};
    const char* outputs[] = {"output0"};
    const auto prepared = Clock::now();
    auto result = session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
    const auto inferred = Clock::now();
    auto boxes = postprocess(result[0].GetTensorData<float>(), pad, bgr.size());
    const auto end = Clock::now();  // 원본 좌표까지 복원한 직후. CSV 출력은 제외한다.
    return {std::move(boxes), ms(start, prepared), ms(prepared, inferred),
            ms(inferred, end), ms(start, end)};
}

void warm_up(Ort::Session& session, const cv::Mat& frame) {
    for (int i = 0; i < warmup; ++i) infer(session, frame);
}

void print_box(const Box& b) {
    std::cout << b.x1 << ',' << b.y1 << ',' << b.x2 << ',' << b.y2 << ',' << b.conf << '\n';
}

void run_video(Ort::Session& session, const char* path) {
    cv::VideoCapture video(path);
    cv::Mat frame;
    int index = 0;
    std::cout << "frame_index,ms,pre_ms,post_ms,total_ms,x1,y1,x2,y2,conf\n";
    while (video.read(frame)) {
        // 첫 프레임으로만 예열한다. 측정 구간에서는 각 프레임을 딱 한 번 실행한다.
        if (index == 0) warm_up(session, frame);
        const Result result = infer(session, frame);
        // 후보가 없을 때도 시간 기록 한 행을 남긴다.
        const size_t rows = std::max<size_t>(1, result.boxes.size());
        for (size_t i = 0; i < rows; ++i) {
            std::cout << index << ',' << result.inference_ms << ',' << result.pre_ms << ','
                      << result.post_ms << ',' << result.total_ms << ',';
            if (result.boxes.empty()) std::cout << ",,,,\n";
            else print_box(result.boxes[i]);
        }
        ++index;
    }
    if (index == 0) throw std::runtime_error("영상에서 읽은 프레임이 없습니다.");
}

#ifndef _WIN32
// 실제 추적과 구분하기 위해 신뢰도 0.10 이상인 최상위 직접 검출만 표시한다.
bool draw_plate(cv::Mat& image, int frame, const std::vector<Box>& boxes) {
    const bool found = !boxes.empty() && boxes.front().conf >= 0.10f;
    const cv::Scalar color = found ? cv::Scalar(95, 230, 100) : cv::Scalar(80, 80, 255);
    std::ostringstream text;
    text << "Frame " << frame << "  Plate ";
    if (found) {
        const Box& b = boxes.front();
        cv::rectangle(image, {cvRound(b.x1), cvRound(b.y1)}, {cvRound(b.x2), cvRound(b.y2)}, color, 3);
        cv::Point center(cvRound((double(b.x1) + b.x2) / 2), cvRound((double(b.y1) + b.y2) / 2));
        cv::drawMarker(image, center, color, cv::MARKER_CROSS, 24, 4);
        text << "DIRECT " << std::fixed << std::setprecision(3) << b.conf;
    } else {
        text << "NO DIRECT";
    }
    cv::rectangle(image, {8, 8}, {std::min(460, image.cols - 1), 49}, {24, 24, 24}, -1);
    cv::putText(image, text.str(), {16, 36}, cv::FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv::LINE_AA);
    return found;
}

void save_overlay(Ort::Session& session, const char* source, const char* output) {
    // 예열 영상은 닫고 타이머를 시작한 뒤 다시 첫 장부터 디코딩한다.
    warm_up(session, read_frame(source, 0));
    std::signal(SIGPIPE, SIG_IGN);
    int frames = 0, direct = 0;
    double decode = 0, detect = 0, draw = 0, write = 0;
    const auto start = Clock::now();
    cv::VideoCapture video(source);
    cv::Mat frame;
    if (!video.read(frame)) throw std::runtime_error("첫 프레임 읽기 실패");
    const double fps = video.get(cv::CAP_PROP_FPS);
    H264Writer writer(output, frame.size(), fps);
    const auto opened = Clock::now();
    while (true) {
        const auto t0 = Clock::now();
        const auto result = infer(session, frame);
        const auto t1 = Clock::now();
        direct += draw_plate(frame, frames++, result.boxes);
        const auto t2 = Clock::now();
        writer.write_frame(frame);
        const auto t3 = Clock::now();
        const bool ok = video.read(frame);
        const auto t4 = Clock::now();
        detect += ms(t0, t1);
        draw += ms(t1, t2);
        write += ms(t2, t3);
        decode += ms(t3, t4);
        if (!ok) break;
    }
    const auto closing = Clock::now();
    video.release();
    if (!writer.finish()) throw std::runtime_error("H.264 영상 저장 실패");
    const auto end = Clock::now();
    std::cout << "frames,direct,open_ms,decode_ms,detect_ms,draw_ms,write_ms,finish_ms,total_ms\n"
              << frames << ',' << direct << ',' << ms(start, opened) << ',' << decode << ','
              << detect << ',' << draw << ',' << write << ',' << ms(closing, end) << ','
              << ms(start, end) << '\n';
}
#endif

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 5) {
        std::cerr << "사용법: plate_infer MODEL.onnx INPUT [반복 횟수] [영상 프레임 번호]\n"
                  << "전체 영상: plate_infer MODEL.onnx VIDEO --video\n"
                  << "MP4 저장: plate_infer MODEL.onnx VIDEO --save OUTPUT.mp4\n";
        return 2;
    }
    const bool full_video = argc == 4 && std::string(argv[3]) == "--video";
    // Ort::Session은 그래프를 한 번 읽어 실행할 준비를 한다. 매번 Run만 호출한다.
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "plate");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(4);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ORT_SEQUENTIAL);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    Ort::Session session(env, argv[1], options);
    const auto input = session.GetInputTypeInfo(0);
    const auto output = session.GetOutputTypeInfo(0);
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1 ||
        input.GetTensorTypeAndShapeInfo().GetShape() != input_shape ||
        output.GetTensorTypeAndShapeInfo().GetShape() != output_shape ||
        input.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("FP32 원판 모델 [1,3,640,384] → [1,5,5040]을 지정하세요.");
    }

    std::cout << std::setprecision(9);  // float32를 CSV에서 다시 읽어도 같은 값이 되도록 한다.
    if (full_video) {
        run_video(session, argv[2]);
        return 0;
    }
    if (argc == 5 && std::string(argv[3]) == "--save") {
#ifndef _WIN32
        save_overlay(session, argv[2], argv[4]);
        return 0;
#else
        throw std::runtime_error("영상 저장은 macOS 또는 Linux에서 지원합니다.");
#endif
    }
    const int runs = argc >= 4 ? std::stoi(argv[3]) : 100;
    const int frame = argc == 5 ? std::stoi(argv[4]) : -1;
    if (runs < 1 || (argc == 5 && frame < 0)) {
        throw std::invalid_argument("반복 횟수는 1 이상, 프레임 번호는 0 이상이어야 합니다.");
    }
    const cv::Mat bgr = read_frame(argv[2], frame);
    if (bgr.empty()) throw std::runtime_error("이미지를 읽을 수 없습니다.");
    warm_up(session, bgr);
    double elapsed = 0;
    Result result;
    for (int i = 0; i < runs; ++i) {
        result = infer(session, bgr);
        elapsed += result.inference_ms;
    }
    std::cout << "mean_ms=" << elapsed / runs << "\nx1,y1,x2,y2,conf\n";
    for (const Box& box : result.boxes) print_box(box);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "오류: " << e.what() << '\n';
    return 1;
}
