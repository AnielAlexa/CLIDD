"""
Pure PyTorch implementation of deformable_sample_project.
This replaces the Triton kernel with standard PyTorch operations for ONNX/TensorRT export.
"""

import torch
import torch.nn.functional as F


def deformable_sample_project_pytorch(
    input: torch.Tensor,  # [B, H, W, C_in] if is_input_nhwc else [B, C_in, H, W]
    grid: torch.Tensor,   # [B, N, M, 2] normalized coordinates in [-1, 1]
    weight: torch.Tensor, # [C_out, C_in, 1, M]
    bias: torch.Tensor | None,  # [C_out] or None
    *,
    is_input_nhwc: bool = False,
    align_corners: bool = False
) -> torch.Tensor:
    """
    Pure PyTorch implementation matching the Triton kernel behavior.
    
    For each keypoint (N), samples at M grid locations, projects through weights.
    
    Args:
        input: Dense feature map [B, C_in, H, W] or [B, H, W, C_in]
        grid: Sample coordinates [B, N, M, 2] in normalized [-1, 1] space
        weight: Projection weights [C_out, C_in, 1, M]
        bias: Optional bias [C_out]
        is_input_nhwc: If True, input is NHWC format
        align_corners: Align corners for grid_sample
        
    Returns:
        output: [B, N, C_out] projected features
    """
    # Convert to NCHW if needed
    if is_input_nhwc:
        input = input.permute(0, 3, 1, 2).contiguous()  # [B, C_in, H, W]
    
    B, C_in, H, W = input.shape
    _, N, M, _ = grid.shape
    C_out = weight.shape[0]
    
    # Reshape grid for grid_sample: [B, N*M, 1, 2]
    grid_flat = grid.reshape(B, N * M, 1, 2)
    
    # Sample from input: [B, C_in, N*M, 1]
    sampled = F.grid_sample(input, grid_flat, mode='bilinear', 
                            padding_mode='zeros', align_corners=align_corners)
    
    # Reshape: [B, C_in, N, M]
    sampled = sampled.squeeze(-1).reshape(B, C_in, N, M)
    
    # Apply weights: weight is [C_out, C_in, 1, M]
    # We need to compute: output[b, n, c_out] = sum_{c_in, m} sampled[b, c_in, n, m] * weight[c_out, c_in, 0, m]
    
    # Reshape for einsum: sampled [B, N, C_in, M], weight [C_out, C_in, M]
    sampled = sampled.permute(0, 2, 1, 3)  # [B, N, C_in, M]
    weight_squeezed = weight.squeeze(2)     # [C_out, C_in, M]
    
    # Einsum: [B, N, C_in, M] x [C_out, C_in, M] -> [B, N, C_out]
    output = torch.einsum('bncm,ocm->bno', sampled, weight_squeezed)
    
    # Add bias
    if bias is not None:
        output = output + bias
    
    return output


def verify_against_triton():
    """
    Verify that the pure PyTorch implementation matches the Triton version.
    """
    import sys
    sys.path.insert(0, '/home/aniel/skyline_drone/CLIDD')
    from model.triton_plugin import deformable_sample_project
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("Verifying Pure PyTorch vs Triton Deformable Sampling")
    print("=" * 60)
    
    # Test parameters
    B, H, W, C_in = 1, 240, 320, 16  # Typical feature map size
    N = 50  # Number of keypoints
    M = 16  # Sample points per keypoint
    C_out = 96  # Output channels (M*2*3 for offset prediction)
    
    max_errors = []
    mean_errors = []
    
    for trial in range(10):
        # Create test inputs (NHWC format as used in CLIDD)
        input_nhwc = torch.randn(B, H, W, C_in, device=device, dtype=torch.float32)
        grid = torch.randn(B, N, M, 2, device=device, dtype=torch.float32) * 0.5  # Normalized coords
        weight = torch.randn(C_out, C_in, 1, M, device=device, dtype=torch.float32) * 0.1
        bias = torch.randn(C_out, device=device, dtype=torch.float32) * 0.1
        
        # Triton version
        with torch.no_grad():
            triton_output = deformable_sample_project(
                input_nhwc, grid, weight, bias, 
                is_input_nhwc=True, align_corners=False
            )
        
        # PyTorch version  
        with torch.no_grad():
            pytorch_output = deformable_sample_project_pytorch(
                input_nhwc, grid, weight, bias,
                is_input_nhwc=True, align_corners=False
            )
        
        # Compare
        diff = (triton_output - pytorch_output).abs()
        max_err = diff.max().item()
        mean_err = diff.mean().item()
        max_errors.append(max_err)
        mean_errors.append(mean_err)
        
        print(f"  Trial {trial+1}: max_err={max_err:.2e}, mean_err={mean_err:.2e}")
    
    print(f"\n--- Summary (10 trials) ---")
    print(f"  Max error range: [{min(max_errors):.2e}, {max(max_errors):.2e}]")
    print(f"  Mean error range: [{min(mean_errors):.2e}, {max(mean_errors):.2e}]")
    
    if max(max_errors) < 1e-4:
        print(f"\n✓ PASSED: Max error < 1e-4")
        return True
    else:
        print(f"\n✗ FAILED: Max error >= 1e-4")
        return False


if __name__ == '__main__':
    verify_against_triton()
