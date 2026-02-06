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

# Include directories
include_directories(${OpenCV_INCLUDE_DIRS})

# Create executable
add_executable(clidd_inference main.cpp)
target_link_libraries(clidd_inference
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
)
set_target_properties(clidd_inference PROPERTIES
    CXX_STANDARD 17
)

# Matching executable
add_executable(clidd_match match.cpp)
target_link_libraries(clidd_match
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
)
set_target_properties(clidd_match PROPERTIES
    CXX_STANDARD 17
)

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
