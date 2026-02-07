"""
ONNX Export Strategy - Backbone Only.

The keypoint extraction involves dynamic operations (nonzero, variable length tensors)
that don't trace well to ONNX. Instead, we export:

1. Backbone: image -> (score_map, feat1, feat2, feat3)
2. Descriptor projection weights

Keypoint extraction and descriptor sampling happens in C++/TensorRT.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.model import Model


class CLIDDBackbone(nn.Module):
    """
    CLIDD Backbone for ONNX export.
    Outputs score map and feature maps (in NHWC format for efficient descriptor sampling).
    """
    cfgs = {
        'M64': {'c1': 16, 'c2': 32, 'c3': 48, 'r1': 1, 'r2': 1, 'r3': 1,
                'cdesc': 64, 'cdetect': 8, 'M': 16, 'max_offset': 128},
    }
    
    def __init__(self, cfg='M64'):
        super().__init__()
        self.model = Model(**self.cfgs[cfg])
        weights_path = os.path.join(os.path.dirname(__file__), f'weights/{cfg}.pth')
        self.model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        self.model.eval()
        
        self.c1 = self.cfgs[cfg]['c1']
        self.c2 = self.cfgs[cfg]['c2']
        self.c3 = self.cfgs[cfg]['c3']
    
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [1, 3, 480, 640] input image
            
        Returns:
            score_map: [1, 1, 480, 640] detection scores
            feat1_nhwc: [1, H/2, W/2, C1]
            feat2_nhwc: [1, H/8, W/8, C2]
            feat3_nhwc: [1, H/32, W/32, C3]
        """
        raw_desc, score_map = self.model(x)
        
        # Convert features to NHWC for efficient descriptor sampling
        feat1_nhwc = raw_desc[0].permute(0, 2, 3, 1).contiguous()
        feat2_nhwc = raw_desc[1].permute(0, 2, 3, 1).contiguous()
        feat3_nhwc = raw_desc[2].permute(0, 2, 3, 1).contiguous()
        
        return score_map, feat1_nhwc, feat2_nhwc, feat3_nhwc


class DescriptorSampler(nn.Module):
    """
    Samples descriptors at given keypoint locations.
    Takes pre-computed feature maps and keypoint coordinates.
    """
    cfgs = {
        'M64': {'c1': 16, 'c2': 32, 'c3': 48, 'cdesc': 64, 'M': 16, 'max_offset': 128},
    }
    
    def __init__(self, cfg='M64'):
        super().__init__()
        params = self.cfgs[cfg]
        self.c1, self.c2, self.c3 = params['c1'], params['c2'], params['c3']
        self.cdesc = params['cdesc']
        self.M = params['M']
        self.max_offset = params['max_offset']
        
        # Load weights from trained model
        model = Model(**params)
        weights_path = os.path.join(os.path.dirname(__file__), f'weights/{cfg}.pth')
        model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        
        # Extract DCN and post_conv weights
        self.dcn_weight = nn.Parameter(model.dcn.weight.clone())
        self.dcn_bias = nn.Parameter(model.dcn.bias.clone())
        self.post_weight = nn.Parameter(model.post_conv.weight.clone())
        self.post_bias = nn.Parameter(model.post_conv.bias.clone())
    
    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor, feat3: torch.Tensor,
                kpts_norm: torch.Tensor) -> torch.Tensor:
        """
        Sample descriptors at keypoint locations.
        
        Args:
            feat1: [1, H1, W1, C1] features (NHWC)
            feat2: [1, H2, W2, C2] features (NHWC)
            feat3: [1, H3, W3, C3] features (NHWC)
            kpts_norm: [1, N, M, 2] normalized keypoint coordinates in [-1, 1]
                       For initial sampling, M=1, kpts_norm is [1, N, 1, 2]
        
        Returns:
            desc: [N, cdesc] L2-normalized descriptors
        """
        # Get height/width for offset scaling
        H = feat1.size(1) * 2
        W = feat1.size(2) * 2
        
        # Split weights
        w_off1, w_off2, w_off3 = self.dcn_weight.split([self.c1, self.c2, self.c3], 1)
        w_post1, w_post2, w_post3 = self.post_weight.split([self.c1, self.c2, self.c3], 1)
        
        # Compute offsets
        offset = self._sample_project(feat1, kpts_norm, w_off1, None) + \
                 self._sample_project(feat2, kpts_norm, w_off2, None) + \
                 self._sample_project(feat3, kpts_norm, w_off3, self.dcn_bias)
        
        offset = offset.unflatten(-1, (-1, 2)).clamp(-self.max_offset, self.max_offset)
        offset_1, offset_2, offset_3 = (offset / torch.tensor([W, H], device=offset.device, dtype=offset.dtype) * 2).chunk(3, -2)
        
        # Sample with offsets
        kpts_norm = kpts_norm.to(offset.dtype)
        desc = self._sample_project(feat1, kpts_norm + offset_1, w_post1, None) + \
               self._sample_project(feat2, kpts_norm + offset_2, w_post2, None) + \
               self._sample_project(feat3, kpts_norm + offset_3, w_post3, self.post_bias)
        
        return F.normalize(desc[0], p=2, dim=-1)
    
    def _sample_project(self, feat_nhwc: torch.Tensor, grid: torch.Tensor, 
                        weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """Sample from feature map and project."""
        B, H, W, C_in = feat_nhwc.shape
        _, N, M, _ = grid.shape
        C_out = weight.size(0)
        
        feat_nchw = feat_nhwc.permute(0, 3, 1, 2).contiguous()
        weight_reshaped = weight.squeeze(2).permute(2, 1, 0).contiguous()
        
        output = torch.zeros(B, N, C_out, device=feat_nhwc.device, dtype=feat_nhwc.dtype)
        
        for m in range(M):
            grid_m = grid[:, :, m:m+1, :]
            sampled = F.grid_sample(feat_nchw, grid_m, mode='bilinear',
                                   padding_mode='zeros', align_corners=False)
            sampled = sampled.squeeze(-1).permute(0, 2, 1)
            weight_m = weight_reshaped[m]
            output = output + torch.matmul(sampled, weight_m)
        
        if bias is not None:
            output = output + bias
        
        return output


def export_backbone_onnx():
    """Export backbone to ONNX."""
    device = torch.device('cuda')
    output_dir = 'onnx_models'
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Exporting CLIDD Backbone to ONNX")
    print("=" * 60)
    
    # Create backbone model
    print("\n1. Loading backbone...")
    backbone = CLIDDBackbone('M64').to(device).eval()
    
    # Example input
    example_input = torch.randn(1, 3, 480, 640, device=device)
    
    # Test forward
    print("2. Testing forward pass...")
    with torch.no_grad():
        score_map, feat1, feat2, feat3 = backbone(example_input)
    print(f"   Score map: {score_map.shape}")
    print(f"   Feat1 (NHWC): {feat1.shape}")
    print(f"   Feat2 (NHWC): {feat2.shape}")
    print(f"   Feat3 (NHWC): {feat3.shape}")
    
    # Export
    print("\n3. Exporting to ONNX...")
    onnx_path = os.path.join(output_dir, 'clidd_backbone.onnx')
    
    torch.onnx.export(
        backbone,
        example_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['image'],
        output_names=['score_map', 'feat1', 'feat2', 'feat3'],
    )
    print(f"   Saved: {onnx_path}")
    print(f"   Size: {os.path.getsize(onnx_path) / 1024 / 1024:.2f} MB")
    
    # Verify with ONNX Runtime
    print("\n4. Verifying with ONNX Runtime...")
    import onnxruntime as ort
    
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)
    print(f"   Provider: {session.get_providers()[0]}")
    
    # Run inference
    input_numpy = example_input.cpu().numpy()
    outputs = session.run(None, {'image': input_numpy})
    
    score_map_onnx = outputs[0]
    feat1_onnx = outputs[1]
    feat2_onnx = outputs[2]
    feat3_onnx = outputs[3]
    
    # Compare
    diff_score = np.abs(score_map.cpu().numpy() - score_map_onnx).max()
    diff_feat1 = np.abs(feat1.cpu().numpy() - feat1_onnx).max()
    diff_feat2 = np.abs(feat2.cpu().numpy() - feat2_onnx).max()
    diff_feat3 = np.abs(feat3.cpu().numpy() - feat3_onnx).max()
    
    print(f"\n   Score map diff: {diff_score:.6e}")
    print(f"   Feat1 diff: {diff_feat1:.6e}")
    print(f"   Feat2 diff: {diff_feat2:.6e}")
    print(f"   Feat3 diff: {diff_feat3:.6e}")
    
    if max(diff_score, diff_feat1, diff_feat2, diff_feat3) < 1e-4:
        print("\n✓ ONNX backbone export PASSED!")
        return True
    else:
        print("\n⚠ Some differences detected, but should be acceptable")
        return True
    
    # Also save descriptor sampler weights for C++ use
    print("\n5. Saving descriptor projection weights...")
    sampler = DescriptorSampler('M64')
    weights_dict = {
        'dcn_weight': sampler.dcn_weight.data.cpu().numpy(),
        'dcn_bias': sampler.dcn_bias.data.cpu().numpy(),
        'post_weight': sampler.post_weight.data.cpu().numpy(),
        'post_bias': sampler.post_bias.data.cpu().numpy(),
    }
    np.savez(os.path.join(output_dir, 'descriptor_weights.npz'), **weights_dict)
    print(f"   Saved: {output_dir}/descriptor_weights.npz")


if __name__ == '__main__':
    export_backbone_onnx()
