cmake_minimum_required(VERSION 3.18)
project(clidd_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set C++11 ABI to match libtorch (cxx11-abi version)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=1)

# Find LibTorch
set(CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../libtorch")
find_package(Torch REQUIRED)

# Find OpenCV with required components
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d)

# Find CUDA for TensorRT
find_package(CUDA REQUIRED)

# Find TensorRT (update paths as needed for your system)
set(TensorRT_ROOT "/usr" CACHE PATH "Path to TensorRT installation")
find_path(TensorRT_INCLUDE_DIR NvInfer.h
    HINTS ${TensorRT_ROOT}
    PATH_SUFFIXES include)
find_library(TensorRT_LIBRARY nvinfer
    HINTS ${TensorRT_ROOT}
    PATH_SUFFIXES lib lib64)
find_library(TensorRT_ONNX_LIBRARY nvonnxparser
    HINTS ${TensorRT_ROOT}
    PATH_SUFFIXES lib lib64)

# Include directories
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${TensorRT_INCLUDE_DIR})

# LibTorch-based executable (original)
add_executable(clidd_inference main.cpp)
target_link_libraries(clidd_inference
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
)
set_target_properties(clidd_inference PROPERTIES
    CXX_STANDARD 17
)

# LibTorch matching executable
add_executable(clidd_match match.cpp)
target_link_libraries(clidd_match
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
)
set_target_properties(clidd_match PROPERTIES
    CXX_STANDARD 17
)

# TensorRT-based executable (new)
if(TensorRT_LIBRARY)
    add_executable(clidd_tensorrt 
        main_tensorrt.cpp
        tensorrt_inference.cpp
    )
    target_include_directories(clidd_tensorrt PRIVATE ${CUDA_INCLUDE_DIRS})
    target_link_libraries(clidd_tensorrt
        ${OpenCV_LIBS}
        ${CUDA_CUDART_LIBRARY}
        ${TensorRT_LIBRARY}
        ${TensorRT_ONNX_LIBRARY}
    )
    target_link_directories(clidd_tensorrt PRIVATE ${CUDA_TOOLKIT_ROOT_DIR}/lib64)
    set_target_properties(clidd_tensorrt PROPERTIES
        CXX_STANDARD 17
    )
    message(STATUS "TensorRT found, building clidd_tensorrt executable")
else()
    message(WARNING "TensorRT not found, skipping clidd_tensorrt")
endif()

# Copy TorchScript models to build directory
add_custom_command(TARGET clidd_inference POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_SOURCE_DIR}/../torchscript_models/clidd_m64_backbone.pt
    ${CMAKE_CURRENT_BINARY_DIR}/clidd_m64_backbone.pt
)

add_custom_command(TARGET clidd_match POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_SOURCE_DIR}/../torchscript_models/clidd_m64_full.pt
    ${CMAKE_CURRENT_BINARY_DIR}/clidd_m64_full.pt
)
