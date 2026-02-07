"""
Test if the PyTorch implementation produces the same matching results as Triton.
This is the real validation - numerical differences don't matter if matches are the same.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from clidd import CLIDD


def deformable_sample_project_pytorch(
    input: torch.Tensor,  # [B, H, W, C_in] NHWC format
    grid: torch.Tensor,   # [B, N, M, 2]
    weight: torch.Tensor, # [C_out, C_in, 1, M]
    bias: torch.Tensor | None,
    *,
    is_input_nhwc: bool = True,
    align_corners: bool = False
) -> torch.Tensor:
    """Pure PyTorch version of deformable_sample_project"""
    assert is_input_nhwc, "Expected NHWC input format"
    
    B, H, W, C_in = input.shape
    _, N, M, _ = grid.shape
    C_out = weight.shape[0]
    
    input_nchw = input.permute(0, 3, 1, 2).contiguous()
    weight_reshaped = weight.squeeze(2).permute(2, 1, 0).contiguous()
    
    output = torch.zeros(B, N, C_out, device=input.device, dtype=input.dtype)
    
    for m in range(M):
        grid_m = grid[:, :, m:m+1, :]
        sampled = F.grid_sample(input_nchw, grid_m, mode='bilinear',
                               padding_mode='zeros', align_corners=align_corners)
        sampled = sampled.squeeze(-1).permute(0, 2, 1)
        weight_m = weight_reshaped[m]
        output = output + torch.matmul(sampled, weight_m)
    
    if bias is not None:
        output = output + bias
    
    return output


class CLIDDPyTorch(CLIDD):
    """
    CLIDD with pure PyTorch sampling (no Triton).
    """
    
    def sample_pytorch(self, dense, kpts):
        """Sample descriptors using pure PyTorch"""
        H, W = dense[0].shape[-2:]
        H = H * 2
        W = W * 2
        c0 = dense[0].shape[1]
        c1 = dense[1].shape[1]
        c2 = dense[2].shape[1]

        weight_offset1, weight_offset2, weight_offset3 = self.model.dcn.weight.split([c0, c1, c2], 1)
        bias_offset = self.model.dcn.bias
        weight_post1, weight_post2, weight_post3 = self.model.post_conv.weight.split([c0, c1, c2], 1)
        bias_post = self.model.post_conv.bias
        
        dense[0] = dense[0].permute(0,2,3,1).contiguous()
        dense[1] = dense[1].permute(0,2,3,1).contiguous()
        dense[2] = dense[2].permute(0,2,3,1).contiguous()

        offset = deformable_sample_project_pytorch(dense[0], kpts, weight_offset1, None, is_input_nhwc=True, align_corners=False) + \
                 deformable_sample_project_pytorch(dense[1], kpts, weight_offset2, None, is_input_nhwc=True, align_corners=False) + \
                 deformable_sample_project_pytorch(dense[2], kpts, weight_offset3, bias_offset, is_input_nhwc=True, align_corners=False)
        
        offset = offset.unflatten(-1, (-1, 2)).clamp(-self.model.max_offset, self.model.max_offset)
        offset_1, offset_2, offset_3 = (offset / torch.tensor([W, H]).to(kpts) * 2).chunk(3, -2)
        kpts = kpts.to(offset)
        
        desc = deformable_sample_project_pytorch(dense[0], kpts + offset_1, weight_post1, None, is_input_nhwc=True, align_corners=False) + \
               deformable_sample_project_pytorch(dense[1], kpts + offset_2, weight_post2, None, is_input_nhwc=True, align_corners=False) + \
               deformable_sample_project_pytorch(dense[2], kpts + offset_3, weight_post3, bias_post, is_input_nhwc=True, align_corners=False)
        return F.normalize(desc, 2, -1)


def main():
    print("=" * 60)
    print("Comparing CLIDD Matching: Triton vs Pure PyTorch")
    print("=" * 60)
    
    device = torch.device('cuda')
    
    # Load models
    print("\nLoading models...")
    model_triton = CLIDD('M64', top_k=50, radius=2).to(device).eval()
    model_pytorch = CLIDDPyTorch('M64', top_k=50, radius=2).to(device).eval()
    
    # Load images
    img1 = cv2.imread('image2.png')
    img2 = cv2.imread('image3.png')
    img1 = cv2.resize(img1, (640, 480))
    img2 = cv2.resize(img2, (640, 480))
    
    img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    
    tensor1 = torch.from_numpy(img1_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor2 = torch.from_numpy(img2_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor1 = tensor1.to(device)
    tensor2 = tensor2.to(device)
    
    # Process with Triton
    print("\nTriton version:")
    with torch.no_grad():
        result1_triton = model_triton(tensor1)[0]
        result2_triton = model_triton(tensor2)[0]
    
    kpts1_triton = result1_triton['keypoints']
    desc1_triton = result1_triton['descriptors']
    kpts2_triton = result2_triton['keypoints']
    desc2_triton = result2_triton['descriptors']
    
    print(f"  Image1 keypoints: {kpts1_triton.shape[0]}, descriptors: {desc1_triton.shape}")
    print(f"  Image2 keypoints: {kpts2_triton.shape[0]}, descriptors: {desc2_triton.shape}")
    
    # Match with Triton
    idx1_triton, idx2_triton = model_triton.match(desc1_triton, desc2_triton, beta=20)
    print(f"  Matches: {len(idx1_triton)}")
    
    # Process with PyTorch version
    print("\nPyTorch version:")
    with torch.no_grad():
        # Get raw outputs
        B, _, oH, oW = tensor1.shape
        nH = oH // 32 * 32
        nW = oW // 32 * 32
        size = torch.tensor([nW, nH], dtype=tensor1.dtype, device=device)
        
        raw_desc1, raw_detect1 = model_pytorch.model(tensor1)
        raw_desc2, raw_detect2 = model_pytorch.model(tensor2)
        
        # Get keypoints (same as Triton since it's the same model)
        # Sample descriptors with PyTorch
        kpts1_norm = (kpts1_triton + 0.5).reshape(1, -1, 1, 2) / size * 2 - 1
        kpts2_norm = (kpts2_triton + 0.5).reshape(1, -1, 1, 2) / size * 2 - 1
        
        desc1_pytorch = model_pytorch.sample_pytorch([r.clone() for r in raw_desc1], kpts1_norm)[0]
        desc2_pytorch = model_pytorch.sample_pytorch([r.clone() for r in raw_desc2], kpts2_norm)[0]
    
    print(f"  Image1 descriptors: {desc1_pytorch.shape}")
    print(f"  Image2 descriptors: {desc2_pytorch.shape}")
    
    # Compare descriptor similarity
    desc_diff1 = (desc1_triton - desc1_pytorch).abs()
    desc_diff2 = (desc2_triton - desc2_pytorch).abs()
    print(f"\n  Descriptor difference Image1: max={desc_diff1.max():.4f}, mean={desc_diff1.mean():.4f}")
    print(f"  Descriptor difference Image2: max={desc_diff2.max():.4f}, mean={desc_diff2.mean():.4f}")
    
    # Match with PyTorch descriptors
    idx1_pytorch, idx2_pytorch = model_pytorch.match(desc1_pytorch, desc2_pytorch, beta=20)
    print(f"  Matches: {len(idx1_pytorch)}")
    
    # Compare matches
    print("\n--- Match Comparison ---")
    print(f"  Triton matches: {len(idx1_triton)}")
    print(f"  PyTorch matches: {len(idx1_pytorch)}")
    
    # Check overlap
    triton_pairs = set(zip(idx1_triton.tolist(), idx2_triton.tolist()))
    pytorch_pairs = set(zip(idx1_pytorch.tolist(), idx2_pytorch.tolist()))
    common = triton_pairs & pytorch_pairs
    
    print(f"  Common matches: {len(common)}")
    print(f"  Only in Triton: {len(triton_pairs - pytorch_pairs)}")
    print(f"  Only in PyTorch: {len(pytorch_pairs - triton_pairs)}")
    
    if len(common) == len(triton_pairs) == len(pytorch_pairs):
        print("\n✓ PERFECT MATCH - All matches identical!")
    elif len(common) >= 0.9 * max(len(triton_pairs), len(pytorch_pairs)):
        print("\n✓ EXCELLENT - 90%+ matches identical")
    else:
        print("\n⚠ DIFFERENCES - Matches differ significantly")


if __name__ == '__main__':
    main()
