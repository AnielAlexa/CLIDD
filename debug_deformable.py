"""
Debug the numerical difference between PyTorch and Triton implementations.
"""

import torch
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.triton_plugin import deformable_sample_project


def deformable_sample_project_pytorch_v2(
    input: torch.Tensor,  # [B, H, W, C_in] NHWC format
    grid: torch.Tensor,   # [B, N, M, 2]
    weight: torch.Tensor, # [C_out, C_in, 1, M]
    bias: torch.Tensor | None,
    *,
    is_input_nhwc: bool = True,
    align_corners: bool = False
) -> torch.Tensor:
    """
    Rewritten to more closely match Triton kernel accumulation order.
    The Triton kernel accumulates across M first, then across C_in.
    """
    assert is_input_nhwc, "Expected NHWC input format"
    
    B, H, W, C_in = input.shape
    _, N, M, _ = grid.shape
    C_out = weight.shape[0]
    
    # Convert input to NCHW for grid_sample
    input_nchw = input.permute(0, 3, 1, 2).contiguous()  # [B, C_in, H, W]
    
    # Weight is [C_out, C_in, 1, M] - reshape to [M, C_in, C_out] to match Triton
    weight_reshaped = weight.squeeze(2).permute(2, 1, 0).contiguous()  # [M, C_in, C_out]
    
    # Process each M individually to match Triton accumulation order
    output = torch.zeros(B, N, C_out, device=input.device, dtype=input.dtype)
    
    for m in range(M):
        # Grid for this m: [B, N, 1, 2]
        grid_m = grid[:, :, m:m+1, :]  # Keep dims for grid_sample
        
        # Sample: [B, C_in, N, 1]
        sampled = F.grid_sample(input_nchw, grid_m, mode='bilinear',
                               padding_mode='zeros', align_corners=align_corners)
        
        # Reshape: [B, N, C_in]
        sampled = sampled.squeeze(-1).permute(0, 2, 1)  # [B, N, C_in]
        
        # Project: [B, N, C_in] @ [C_in, C_out] -> [B, N, C_out]
        weight_m = weight_reshaped[m]  # [C_in, C_out]
        output = output + torch.matmul(sampled, weight_m)
    
    # Add bias
    if bias is not None:
        output = output + bias
    
    return output


def main():
    device = torch.device('cuda')
    
    print("=" * 60)
    print("Debug: Comparing Triton vs PyTorch v2 (M-loop order)")
    print("=" * 60)
    
    # Small test case for debugging
    B, H, W, C_in = 1, 8, 8, 4
    N = 3
    M = 2
    C_out = 6
    
    torch.manual_seed(42)
    input_nhwc = torch.randn(B, H, W, C_in, device=device, dtype=torch.float32)
    grid = torch.tensor([[
        [[0.0, 0.0], [0.5, 0.5]],  # Keypoint 0 with 2 samples
        [[0.2, 0.3], [0.7, 0.8]],  # Keypoint 1
        [[-0.5, -0.5], [0.1, 0.1]],  # Keypoint 2
    ]], device=device, dtype=torch.float32)
    weight = torch.randn(C_out, C_in, 1, M, device=device, dtype=torch.float32) * 0.1
    bias = torch.randn(C_out, device=device, dtype=torch.float32) * 0.1
    
    print(f"\nInput shapes:")
    print(f"  input_nhwc: {input_nhwc.shape}")
    print(f"  grid: {grid.shape}")
    print(f"  weight: {weight.shape}")
    print(f"  bias: {bias.shape}")
    
    # Triton
    with torch.no_grad():
        triton_out = deformable_sample_project(
            input_nhwc, grid, weight, bias,
            is_input_nhwc=True, align_corners=False
        )
    
    # PyTorch v2
    with torch.no_grad():
        pytorch_out = deformable_sample_project_pytorch_v2(
            input_nhwc, grid, weight, bias,
            is_input_nhwc=True, align_corners=False
        )
    
    print(f"\nOutput shapes:")
    print(f"  Triton: {triton_out.shape}")
    print(f"  PyTorch: {pytorch_out.shape}")
    
    diff = (triton_out - pytorch_out).abs()
    print(f"\nDifference:")
    print(f"  Max: {diff.max().item():.6e}")
    print(f"  Mean: {diff.mean().item():.6e}")
    
    print(f"\nTriton output:\n{triton_out}")
    print(f"\nPyTorch output:\n{pytorch_out}")
    
    # Test with larger samples
    print("\n" + "=" * 60)
    print("Testing with larger inputs (10 trials)")
    print("=" * 60)
    
    B, H, W, C_in = 1, 240, 320, 16
    N, M, C_out = 50, 16, 96
    
    for trial in range(10):
        input_nhwc = torch.randn(B, H, W, C_in, device=device) 
        grid = torch.randn(B, N, M, 2, device=device) * 0.5
        weight = torch.randn(C_out, C_in, 1, M, device=device) * 0.1
        bias = torch.randn(C_out, device=device) * 0.1
        
        with torch.no_grad():
            triton_out = deformable_sample_project(
                input_nhwc, grid, weight, bias,
                is_input_nhwc=True, align_corners=False
            )
            pytorch_out = deformable_sample_project_pytorch_v2(
                input_nhwc, grid, weight, bias,
                is_input_nhwc=True, align_corners=False
            )
        
        diff = (triton_out - pytorch_out).abs()
        print(f"  Trial {trial+1}: max_err={diff.max().item():.2e}, mean_err={diff.mean().item():.2e}")


if __name__ == '__main__':
    main()
