cmake_minimum_required(VERSION 3.18)
project(wlcv_plate LANGUAGES CXX)

# OpenCV_DIR에는 OpenCVConfig.cmake가 들어 있는 폴더를 지정한다.
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)

# 공식 SDK와 Homebrew는 헤더를 설치하는 위치가 다를 수 있다.
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime 설치 폴더 (include, lib의 상위)")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS "${ONNXRUNTIME_ROOT}/include"
    PATH_SUFFIXES onnxruntime onnxruntime/core/session
    REQUIRED)
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
    HINTS "${ONNXRUNTIME_ROOT}/lib" REQUIRED)

add_executable(plate_infer main.cpp)
target_compile_features(plate_infer PRIVATE cxx_std_17)
target_include_directories(plate_infer PRIVATE ${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(plate_infer PRIVATE ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")
