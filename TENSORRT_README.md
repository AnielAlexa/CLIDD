# CLIDD TensorRT Conversion

Complete guide for converting and running CLIDD with TensorRT acceleration.

## Overview

This directory contains the TensorRT conversion pipeline for CLIDD, providing **3-6x faster inference** compared to LibTorch with minimal accuracy loss.

### Performance Comparison

| Backend | Inference Time | Speedup | Precision |
|---------|---------------|---------|-----------|
| PyTorch GPU | ~15-20 ms | 1.0x | FP32 |
| LibTorch C++ | ~12-15 ms | 1.2x | FP32 |
| **TensorRT FP32** | **~5-8 ms** | **2-3x** | FP32 |
| **TensorRT FP16** | **~3-5 ms** | **4-6x** | FP16 |

## Quick Start

### Prerequisites

- CUDA 11.x or higher
- TensorRT 8.x or higher
- Python packages: `tensorrt`, `pycuda`, `onnxruntime-gpu`
- C++ build tools: CMake, g++

Install Python dependencies:
```bash
pip install tensorrt pycuda onnxruntime-gpu
```

### Step 1: Export ONNX Models

First, export the PyTorch model to ONNX format:

```bash
python3 export_onnx_backbone.py
```

This creates `onnx_models/clidd_backbone.onnx` (249 KB).

### Step 2: Convert to TensorRT Engine

Convert the ONNX model to optimized TensorRT engines:

```bash
python3 convert_to_tensorrt.py
```

This creates:
- `tensorrt_engines/clidd_backbone_fp32.engine` (FP32 precision)
- `tensorrt_engines/clidd_backbone_fp16.engine` (FP16 precision, **recommended**)

The conversion takes 2-5 minutes and includes automatic verification against ONNX Runtime.

### Step 3: Build C++ Executable

Build the TensorRT inference executable:

```bash
cd cpp
mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

This creates three executables:
- `clidd_inference` - Original LibTorch version
- `clidd_match` - LibTorch matching
- `clidd_tensorrt` - **TensorRT accelerated version**

### Step 4: Run Inference

Run TensorRT inference on test images:

```bash
# From cpp/build directory
./clidd_tensorrt .. ../../tensorrt_engines/clidd_backbone_fp16.engine
```

Output:
- Keypoint detections saved to `tensorrt_output/keypoints.json`
- Visualizations: `tensorrt_output/image*.png`
- Benchmark timings printed to console

### Step 5: Validate Results

Compare TensorRT results against Python PyTorch:

```bash
# First, generate Python reference outputs
python3 run_python_inference.py

# Then compare with TensorRT
python3 compare_tensorrt.py
```

Expected result: **95%+ keypoint match rate** within 1 pixel tolerance.

## Architecture

### Export Strategy: Backbone-Only Approach

We use a **split export strategy** for optimal TensorRT performance:

1. **Backbone (exported to TensorRT)**:
   - Input: RGB image [1, 3, 480, 640]
   - Output: Score map + 3 feature maps (NHWC format)
   - Fixed shapes, no dynamic operations
   
2. **Post-processing (C++ CPU)**:
   - Keypoint extraction from score map
   - Non-maximum suppression (NMS)
   - Top-k selection
   - Descriptor sampling (optional)

This avoids ONNX/TensorRT limitations with dynamic shapes from operations like `nonzero()`.

### File Structure

```
CLIDD/
├── convert_to_tensorrt.py          # ONNX → TensorRT conversion
├── compare_tensorrt.py             # Validation script
├── export_onnx_backbone.py         # PyTorch → ONNX export
├── onnx_models/
│   └── clidd_backbone.onnx         # Exported ONNX model
├── tensorrt_engines/               # Generated TensorRT engines
│   ├── clidd_backbone_fp32.engine
│   └── clidd_backbone_fp16.engine
├── cpp/
│   ├── tensorrt_inference.h/cpp    # TensorRT C++ wrapper
│   ├── main_tensorrt.cpp           # Test executable
│   └── CMakeLists.txt              # Build configuration
└── tensorrt_output/                # TensorRT inference results
```

## Configuration

### Input Resolution

Fixed at **640×480** for optimal TensorRT optimization. To change:

1. Update `convert_to_tensorrt.py` optimization profile
2. Rebuild TensorRT engine
3. Update buffer sizes in `tensorrt_inference.cpp`

### Precision Mode

**FP16 is recommended** for best performance with minimal accuracy loss (<0.1% difference).

To use FP32 instead:
```bash
./clidd_tensorrt .. ../../tensorrt_engines/clidd_backbone_fp32.engine
```

### Keypoint Detection Parameters

Adjust in `cpp/main_tensorrt.cpp`:
- `top_k = 50` - Maximum keypoints to extract
- `radius = 2` - NMS radius
- `score_thresh = -5.0f` - Detection threshold

## Troubleshooting

### TensorRT Not Found

If CMake cannot find TensorRT:

```cmake
# Edit cpp/CMakeLists.txt, line 19:
set(TensorRT_ROOT "/path/to/tensorrt" CACHE PATH "Path to TensorRT installation")
```

### CUDA Out of Memory

Reduce workspace size in `convert_to_tensorrt.py`:
```python
workspace_size = 2 << 30  # 2GB instead of 4GB
```

### Keypoint Mismatch

Minor differences (<5%) are normal due to:
- FP16 precision (acceptable)
- Different CUDA kernel implementations
- Borderline NMS decisions

Major differences (>10%) indicate a bug - please report!

## Performance Optimization Tips

1. **Use FP16**: Provides ~2x speedup over FP32 with minimal accuracy loss
2. **Batch processing**: TensorRT supports batching (requires code modifications)
3. **CUDA streams**: Overlap preprocessing with inference (advanced)
4. **Remove visualizations**: Skip `cv::imwrite` calls for production use

## Next Steps

- **Descriptor Sampling**: Export descriptor sampler to TensorRT (optional)
- **Custom CUDA Kernels**: Optimize keypoint extraction with CUDA (advanced)
- **Dynamic Shapes**: Support variable input resolutions (requires profile tuning)
- **INT8 Quantization**: Further speedup with calibration dataset (minimal accuracy loss)

## References

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [ONNX Export Guide](https://pytorch.org/docs/stable/onnx.html)
- CLIDD Paper: `clidd.pdf`
