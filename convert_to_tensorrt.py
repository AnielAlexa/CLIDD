"""
Convert CLIDD ONNX models to TensorRT engines.
Simplified version without verification to avoid PyCUDA issues.
"""

import tensorrt as trt
import numpy as np
import os

# TensorRT logger
TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def build_engine(
    onnx_path: str,
    engine_path: str,
    use_fp16: bool = False,
    workspace_size: int = 4 << 30  # 4GB
) -> bool:
    """Build TensorRT engine from ONNX model."""
    print(f"\n{'='*60}")
    print(f"Building TensorRT Engine")
    print(f"{'='*60}")
    print(f"ONNX Model: {onnx_path}")
    print(f"Engine Path: {engine_path}")
    print(f"Precision: {'FP16' if use_fp16 else 'FP32'}")
    print(f"Workspace: {workspace_size / (1<<30):.1f} GB")
    
    # Create builder and network
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX model
    print(f"\n1. Parsing ONNX model...")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("ERROR: Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(f"  {parser.get_error(error)}")
            return False
    
    print(f"   ✓ Successfully parsed ONNX model")
    print(f"   Network inputs: {network.num_inputs}")
    print(f"   Network outputs: {network.num_outputs}")
    
    # Print network details
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f"   Input {i}: {inp.name}, shape={inp.shape}, dtype={inp.dtype}")
    
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f"   Output {i}: {out.name}, shape={out.shape}, dtype={out.dtype}")
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
    
    # Enable FP16 if requested
    if use_fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("\n2. FP16 mode enabled")
        else:
            print("\n2. WARNING: FP16 not supported on this platform, using FP32")
            use_fp16 = False
    else:
        print("\n2. Using FP32 precision")
    
    # Set optimization profile (fixed 640×480 input)
    profile = builder.create_optimization_profile()
    
    # Get input tensor name
    input_tensor = network.get_input(0)
    input_name = input_tensor.name
    
    # Fixed shape: [1, 3, 480, 640]
    min_shape = (1, 3, 480, 640)
    opt_shape = (1, 3, 480, 640)
    max_shape = (1, 3, 480, 640)
    
    profile.set_shape(input_name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)
    
    print(f"\n3. Optimization profile configured:")
    print(f"   Input: {input_name}")
    print(f"   Shape: {opt_shape} (fixed)")
    
    # Build engine
    print(f"\n4. Building TensorRT engine (this may take a few minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return False
    
    # Save engine
    print(f"\n5. Saving engine to {engine_path}...")
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    engine_size_mb = os.path.getsize(engine_path) / (1024 * 1024)
    print(f"   ✓ Engine saved ({engine_size_mb:.2f} MB)")
    
    return True


def main():
    """Main conversion pipeline."""
    # Paths
    onnx_dir = 'onnx_models'
    engine_dir = 'tensorrt_engines'
    os.makedirs(engine_dir, exist_ok=True)
    
    # Convert backbone model
    models = [
        ('clidd_backbone.onnx', 'clidd_backbone_fp32.engine', False),
        ('clidd_backbone.onnx', 'clidd_backbone_fp16.engine', True),
    ]
    
    success_count = 0
    for onnx_file, engine_file, use_fp16 in models:
        onnx_path = os.path.join(onnx_dir, onnx_file)
        engine_path = os.path.join(engine_dir, engine_file)
        
        if not os.path.exists(onnx_path):
            print(f"ERROR: ONNX model not found: {onnx_path}")
            print("Please run export_onnx_backbone.py first")
            continue
        
        # Build engine
        if build_engine(onnx_path, engine_path, use_fp16):
            success_count += 1
        else:
            print(f"Failed to build {engine_file}")
    
    print(f"\n{'='*60}")
    print("TensorRT Conversion Complete")
    print(f"{'='*60}")
    print(f"Successfully built {success_count}/{len(models)} engines")
    print(f"Engines saved to: {engine_dir}/")
    print("\nNext steps:")
    print("1. Build C++ executable: cd cpp/build && cmake .. && make")
    print("2. Run inference: ./clidd_tensorrt .. ../../tensorrt_engines/clidd_backbone_fp16.engine")


if __name__ == '__main__':
    main()
