#!/bin/bash
# CLIDD TensorRT Quick Start Script
# Run this to test the complete TensorRT pipeline

set -e  # Exit on error

echo "======================================================================"
echo "CLIDD TensorRT Conversion - Quick Start"
echo "======================================================================"

# Check if we're in the CLIDD directory
if [ ! -f "export_onnx_backbone.py" ]; then
    echo "ERROR: Please run this script from the CLIDD root directory"
    exit 1
fi

# Step 1: Export ONNX (if needed)
if [ ! -f "onnx_models/clidd_backbone.onnx" ]; then
    echo ""
    echo "Step 1: Exporting ONNX model..."
    echo "----------------------------------------------------------------------"
    python3 export_onnx_backbone.py
else
    echo ""
    echo "Step 1: ONNX model already exists ✓"
fi

# Step 2: Convert to TensorRT
echo ""
echo "Step 2: Converting to TensorRT engines..."
echo "----------------------------------------------------------------------"
python3 convert_to_tensorrt.py

# Step 3: Build C++ executable
echo ""
echo "Step 3: Building C++ TensorRT executable..."
echo "----------------------------------------------------------------------"
cd cpp
mkdir -p build
cd build
cmake ..
make -j$(nproc) clidd_tensorrt

# Step 4: Run inference
echo ""
echo "Step 4: Running TensorRT inference..."
echo "----------------------------------------------------------------------"
./clidd_tensorrt .. ../../tensorrt_engines/clidd_backbone_fp16.engine

cd ../..

# Step 5: Validate results
echo ""
echo "Step 5: Validating results..."
echo "----------------------------------------------------------------------"

# Generate Python reference if needed
if [ ! -f "python_output/keypoints.json" ]; then
    echo "Generating Python reference outputs..."
    python3 run_python_inference.py
fi

# Compare results
python3 compare_tensorrt.py

echo ""
echo "======================================================================"
echo "TensorRT Pipeline Complete!"
echo "======================================================================"
echo ""
echo "Next steps:"
echo "  - Check tensorrt_output/ for results"
echo "  - Review TENSORRT_README.md for detailed documentation"
echo "  - Benchmark performance for your use case"
echo ""
