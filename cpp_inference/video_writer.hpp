#pragma once

#include <cerrno>
#include <csignal>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include <opencv2/core.hpp>

extern char** environ;

// wlcv/runtime/video_writer.py의 FFmpegWriter와 같은 H.264 설정을 사용한다.
// 셸을 통하지 않고 인자를 전달하므로 공백이 있는 파일 이름도 그대로 처리된다.
class H264Writer {
    pid_t child = -1;
    int input = -1;

public:
    H264Writer(const char* path, cv::Size size, double fps) {
        const auto dimensions = std::to_string(size.width) + "x" + std::to_string(size.height);
        std::vector<std::string> options{
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-video_size", dimensions, "-framerate", std::to_string(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-n", path};
        std::vector<char*> args;
        for (auto& word : options) args.push_back(word.data());
        args.push_back(nullptr);

        int pipe_fd[2];
        if (pipe(pipe_fd) != 0) throw std::runtime_error("인코더 파이프를 열 수 없습니다.");
        // C++가 쓰기 쪽에 보낸 BGR 픽셀을 FFmpeg가 표준 입력에서 읽는다.
        posix_spawn_file_actions_t actions;
        int error = posix_spawn_file_actions_init(&actions);
        if (!error) {
            error = posix_spawn_file_actions_adddup2(&actions, pipe_fd[0], STDIN_FILENO);
            if (!error) error = posix_spawn_file_actions_addclose(&actions, pipe_fd[0]);
            if (!error) error = posix_spawn_file_actions_addclose(&actions, pipe_fd[1]);
            if (!error) error = posix_spawnp(&child, "ffmpeg", &actions, nullptr, args.data(), environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        close(pipe_fd[0]);
        if (error) {
            close(pipe_fd[1]);
            throw std::runtime_error("FFmpeg 실행 실패. 설치와 PATH를 확인하세요.");
        }
        input = pipe_fd[1];
    }

    H264Writer(const H264Writer&) = delete;
    H264Writer& operator=(const H264Writer&) = delete;

    void write_frame(const cv::Mat& frame) {
        if (!frame.isContinuous()) throw std::runtime_error("연속된 BGR 픽셀 배열이 필요합니다.");
        const auto* ptr = frame.data;
        size_t remaining = frame.total() * frame.elemSize();
        while (remaining) {
            const ssize_t count = write(input, ptr, remaining);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) throw std::runtime_error("인코더에 프레임을 보낼 수 없습니다.");
            ptr += count;
            remaining -= count;
        }
    }

    // 마지막 프레임을 보낸 뒤에도 인코딩과 MP4 정리가 남아 있으므로 종료까지 기다린다.
    bool finish() {
        if (input < 0) return true;
        close(input);
        input = -1;
        int status = 0;
        while (waitpid(child, &status, 0) < 0) {
            if (errno != EINTR) return false;
        }
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }

    ~H264Writer() { finish(); }
};
