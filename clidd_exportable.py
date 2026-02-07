"""
Exportable CLIDD Model for ONNX/TensorRT.
Uses pure PyTorch operations (no Triton kernels).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.model import Model


def deformable_sample_project_pytorch(
    input_nhwc: torch.Tensor,  # [B, H, W, C_in]
    grid: torch.Tensor,         # [B, N, M, 2]
    weight: torch.Tensor,       # [C_out, C_in, 1, M]
    bias: torch.Tensor | None,
    align_corners: bool = False
) -> torch.Tensor:
    """Pure PyTorch deformable sampling (ONNX-exportable)."""
    B, H, W, C_in = input_nhwc.shape
    _, N, M, _ = grid.shape
    C_out = weight.shape[0]
    
    input_nchw = input_nhwc.permute(0, 3, 1, 2).contiguous()
    weight_reshaped = weight.squeeze(2).permute(2, 1, 0).contiguous()
    
    output = torch.zeros(B, N, C_out, device=input_nhwc.device, dtype=input_nhwc.dtype)
    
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


class CLIDDExportable(nn.Module):
    """
    Complete CLIDD model exportable to ONNX/TensorRT.
    Uses pure PyTorch operations instead of Triton kernels.
    """
    cfgs = {
        'M64': {'c1': 16, 'c2': 32, 'c3': 48, 'r1': 1, 'r2': 1, 'r3': 1, 
                'cdesc': 64, 'cdetect': 8, 'M': 16, 'max_offset': 128},
    }
    
    def __init__(self, cfg='M64', top_k=50, radius=2, score_thresh=-5):
        super().__init__()
        self.model = Model(**self.cfgs[cfg])
        weights_path = os.path.join(os.path.dirname(__file__), f'weights/{cfg}.pth')
        self.model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        self.model.eval()
        
        self.top_k = top_k
        self.radius = radius
        self.score_thresh = score_thresh
        self.max_offset = self.cfgs[cfg]['max_offset']
        self.cdesc = self.cfgs[cfg]['cdesc']
        self.mp = nn.MaxPool2d(radius * 2 + 1, 1, radius)
    
    def extract_keypoints(self, score_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract keypoints from score map."""
        H = score_map.size(2)
        W = score_map.size(3)
        
        # NMS
        detect1 = (score_map == self.mp(score_map))
        detect1[:, :, :4, :] = False
        detect1[:, :, -4:, :] = False
        detect1[:, :, :, :4] = False
        detect1[:, :, :, -4:] = False
        
        # Score threshold
        detect2 = score_map > self.score_thresh
        detect = (detect1 & detect2).squeeze(0).squeeze(0)
        
        # Get coordinates
        indices = detect.nonzero()
        if indices.size(0) == 0:
            return torch.zeros(0, 2, device=score_map.device), torch.zeros(0, device=score_map.device)
        
        y_idx = indices[:, 0]
        x_idx = indices[:, 1]
        scores = score_map[0, 0, y_idx, x_idx]
        
        # Top-k
        if indices.size(0) > self.top_k:
            top_scores, top_idx = scores.topk(self.top_k)
            indices = indices[top_idx]
            scores = top_scores
        
        kpts = torch.stack([indices[:, 1].float(), indices[:, 0].float()], dim=1)
        return kpts, scores
    
    def sample_descriptors(self, dense: tuple, kpts: torch.Tensor) -> torch.Tensor:
        """Sample descriptors at keypoint locations using pure PyTorch."""
        if kpts.size(0) == 0:
            return torch.zeros(0, self.cdesc, device=kpts.device)
        
        H, W = dense[0].size(2) * 2, dense[0].size(3) * 2
        c0, c1, c2 = dense[0].size(1), dense[1].size(1), dense[2].size(1)
        
        # Get weights
        weight_offset1, weight_offset2, weight_offset3 = self.model.dcn.weight.split([c0, c1, c2], 1)
        bias_offset = self.model.dcn.bias
        weight_post1, weight_post2, weight_post3 = self.model.post_conv.weight.split([c0, c1, c2], 1)
        bias_post = self.model.post_conv.bias
        
        # Convert features to NHWC
        feat0 = dense[0].permute(0, 2, 3, 1).contiguous()
        feat1 = dense[1].permute(0, 2, 3, 1).contiguous()
        feat2 = dense[2].permute(0, 2, 3, 1).contiguous()
        
        # Normalize keypoints to [-1, 1] and reshape for sampling
        kpts_norm = (kpts + 0.5).reshape(1, -1, 1, 2) / torch.tensor([W, H], device=kpts.device) * 2 - 1
        
        # Compute offsets
        offset = deformable_sample_project_pytorch(feat0, kpts_norm, weight_offset1, None) + \
                 deformable_sample_project_pytorch(feat1, kpts_norm, weight_offset2, None) + \
                 deformable_sample_project_pytorch(feat2, kpts_norm, weight_offset3, bias_offset)
        
        offset = offset.unflatten(-1, (-1, 2)).clamp(-self.max_offset, self.max_offset)
        offset_1, offset_2, offset_3 = (offset / torch.tensor([W, H], device=kpts.device) * 2).chunk(3, -2)
        kpts_norm = kpts_norm.to(offset.dtype)
        
        # Sample descriptors with offsets
        desc = deformable_sample_project_pytorch(feat0, kpts_norm + offset_1, weight_post1, None) + \
               deformable_sample_project_pytorch(feat1, kpts_norm + offset_2, weight_post2, None) + \
               deformable_sample_project_pytorch(feat2, kpts_norm + offset_3, weight_post3, bias_post)
        
        return F.normalize(desc[0], p=2, dim=-1)
    
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass: image -> (keypoints, scores, descriptors)
        
        Args:
            x: [1, 3, H, W] input image (H, W should be divisible by 32)
            
        Returns:
            kpts: [N, 2] keypoint coordinates (x, y)
            scores: [N] keypoint scores
            desc: [N, 64] L2-normalized descriptors
        """
        # Get features and score map
        raw_desc, raw_detect = self.model(x)
        
        # Extract keypoints
        kpts, scores = self.extract_keypoints(raw_detect)
        
        # Sample descriptors
        desc = self.sample_descriptors(raw_desc, kpts)
        
        return kpts, scores, desc


def verify_against_original():
    """Verify that exportable model matches original CLIDD."""
    import cv2
    from clidd import CLIDD
    
    device = torch.device('cuda')
    
    print("=" * 60)
    print("Verifying Exportable CLIDD vs Original CLIDD")
    print("=" * 60)
    
    # Load models
    original = CLIDD('M64', top_k=50, radius=2).to(device).eval()
    exportable = CLIDDExportable('M64', top_k=50, radius=2, score_thresh=-5).to(device).eval()
    
    # Load test image
    img = cv2.imread('image2.png')
    img = cv2.resize(img, (640, 480))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor = tensor.to(device)
    
    # Original
    with torch.no_grad():
        result_orig = original(tensor)[0]
    kpts_orig = result_orig['keypoints']
    scores_orig = result_orig['scores']
    desc_orig = result_orig['descriptors']
    
    # Exportable
    with torch.no_grad():
        kpts_exp, scores_exp, desc_exp = exportable(tensor)
    
    print(f"\nOriginal: {kpts_orig.shape[0]} keypoints, desc {desc_orig.shape}")
    print(f"Exportable: {kpts_exp.shape[0]} keypoints, desc {desc_exp.shape}")
    
    # Compare keypoints
    kpts_diff = (kpts_orig - kpts_exp).abs()
    print(f"\nKeypoint diff: max={kpts_diff.max():.4f}, mean={kpts_diff.mean():.4f}")
    
    # Compare scores
    scores_diff = (scores_orig - scores_exp).abs()
    print(f"Score diff: max={scores_diff.max():.4f}, mean={scores_diff.mean():.4f}")
    
    # Compare descriptors
    desc_diff = (desc_orig - desc_exp).abs()
    print(f"Descriptor diff: max={desc_diff.max():.4f}, mean={desc_diff.mean():.4f}")
    
    # Test matching
    print("\n--- Matching Comparison ---")
    idx1_orig, idx2_orig = original.match(desc_orig, desc_orig, beta=20)  # Self-match as sanity check
    
    # For matching, compare actual image pair
    img2 = cv2.imread('image3.png')
    img2 = cv2.resize(img2, (640, 480))
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    tensor2 = torch.from_numpy(img2_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor2 = tensor2.to(device)
    
    with torch.no_grad():
        result2_orig = original(tensor2)[0]
        kpts2_exp, scores2_exp, desc2_exp = exportable(tensor2)
    
    idx1_orig, idx2_orig = original.match(desc_orig, result2_orig['descriptors'], beta=20)
    idx1_exp, idx2_exp = original.match(desc_exp, desc2_exp, beta=20)
    
    print(f"Original matches: {len(idx1_orig)}")
    print(f"Exportable matches: {len(idx1_exp)}")
    
    orig_pairs = set(zip(idx1_orig.tolist(), idx2_orig.tolist()))
    exp_pairs = set(zip(idx1_exp.tolist(), idx2_exp.tolist()))
    common = orig_pairs & exp_pairs
    
    print(f"Common: {len(common)}, Only original: {len(orig_pairs - exp_pairs)}, Only exportable: {len(exp_pairs - orig_pairs)}")
    
    if len(common) == len(orig_pairs) == len(exp_pairs):
        print("\n✓ PERFECT MATCH - Exportable model identical to original!")
        return True
    elif len(common) >= 0.95 * max(len(orig_pairs), len(exp_pairs)):
        print("\n✓ EXCELLENT - 95%+ matches identical")
        return True
    else:
        print("\n⚠ DIFFERENCES - Check implementation")
        return False


if __name__ == '__main__':
    verify_against_original()
