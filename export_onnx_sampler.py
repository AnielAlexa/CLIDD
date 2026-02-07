"""
Export Descriptor Sampler to ONNX.
This handles the deformable sampling given feature maps and keypoint locations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.model import Model


class DescriptorSamplerONNX(nn.Module):
    """
    Descriptor sampler for ONNX export.
    Takes feature maps (NHWC) and keypoint locations, outputs descriptors.
    """
    cfgs = {
        'M64': {'c1': 16, 'c2': 32, 'c3': 48, 'cdesc': 64, 'M': 16, 'max_offset': 128},
    }
    
    def __init__(self, cfg='M64', max_keypoints=100):
        super().__init__()
        params = self.cfgs[cfg]
        self.c1, self.c2, self.c3 = params['c1'], params['c2'], params['c3']
        self.cdesc = params['cdesc']
        self.M = params['M']
        self.max_offset = params['max_offset']
        self.max_keypoints = max_keypoints
        
        # Load weights
        model = Model(c1=params['c1'], c2=params['c2'], c3=params['c3'],
                     r1=1, r2=1, r3=1, cdesc=params['cdesc'], cdetect=8, 
                     M=params['M'], max_offset=params['max_offset'])
        weights_path = os.path.join(os.path.dirname(__file__), f'weights/{cfg}.pth')
        model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        
        # Store weights as parameters
        self.dcn_weight = nn.Parameter(model.dcn.weight.clone())
        self.dcn_bias = nn.Parameter(model.dcn.bias.clone())
        self.post_weight = nn.Parameter(model.post_conv.weight.clone())
        self.post_bias = nn.Parameter(model.post_conv.bias.clone())
        
        # Precompute weight reshapes
        self.register_buffer('W', torch.tensor([640.0]))  # Will be set at runtime
        self.register_buffer('H', torch.tensor([480.0]))
    
    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor, feat3: torch.Tensor,
                kpts: torch.Tensor, n_valid: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat1: [1, H/2, W/2, C1] features NHWC
            feat2: [1, H/8, W/8, C2] features NHWC
            feat3: [1, H/32, W/32, C3] features NHWC
            kpts: [max_keypoints, 2] keypoint (x, y) coordinates in image space
            n_valid: [1] number of valid keypoints
            
        Returns:
            desc: [max_keypoints, cdesc] L2-normalized descriptors (only first n_valid are valid)
        """
        H = feat1.size(1) * 2
        W = feat1.size(2) * 2
        
        # Normalize keypoints to [-1, 1]
        kpts_norm = torch.zeros(1, self.max_keypoints, 1, 2, device=kpts.device, dtype=kpts.dtype)
        kpts_norm[0, :, 0, 0] = (kpts[:, 0] + 0.5) / W * 2 - 1  # x
        kpts_norm[0, :, 0, 1] = (kpts[:, 1] + 0.5) / H * 2 - 1  # y
        
        # Sample and project for offsets
        w_off1, w_off2, w_off3 = self.dcn_weight.split([self.c1, self.c2, self.c3], 1)
        offset = self._sample_project(feat1, kpts_norm, w_off1, None) + \
                 self._sample_project(feat2, kpts_norm, w_off2, None) + \
                 self._sample_project(feat3, kpts_norm, w_off3, self.dcn_bias)
        
        # Reshape and clamp offsets
        offset = offset.view(1, self.max_keypoints, -1, 2).clamp(-self.max_offset, self.max_offset)
        offset_scale = offset / torch.tensor([W, H], device=offset.device, dtype=offset.dtype) * 2
        offset_1, offset_2, offset_3 = offset_scale.chunk(3, dim=2)
        
        # Sample with offsets
        w_post1, w_post2, w_post3 = self.post_weight.split([self.c1, self.c2, self.c3], 1)
        desc = self._sample_project(feat1, kpts_norm + offset_1, w_post1, None) + \
               self._sample_project(feat2, kpts_norm + offset_2, w_post2, None) + \
               self._sample_project(feat3, kpts_norm + offset_3, w_post3, self.post_bias)
        
        # L2 normalize
        desc = F.normalize(desc[0], p=2, dim=-1)
        
        return desc
    
    def _sample_project(self, feat_nhwc: torch.Tensor, grid: torch.Tensor,
                        weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """Bilinear sample and project."""
        feat_nchw = feat_nhwc.permute(0, 3, 1, 2).contiguous()
        B, N, M, _ = grid.shape
        C_out = weight.size(0)
        
        weight_reshaped = weight.squeeze(2).permute(2, 1, 0).contiguous()
        
        output = torch.zeros(B, N, C_out, device=feat_nhwc.device, dtype=feat_nhwc.dtype)
        
        for m in range(M):
            grid_m = grid[:, :, m:m+1, :]
            sampled = F.grid_sample(feat_nchw, grid_m, mode='bilinear',
                                   padding_mode='zeros', align_corners=False)
            sampled = sampled.squeeze(-1).permute(0, 2, 1)
            output = output + torch.matmul(sampled, weight_reshaped[m])
        
        if bias is not None:
            output = output + bias
        
        return output


def export_descriptor_sampler():
    """Export descriptor sampler to ONNX."""
    device = torch.device('cuda')
    output_dir = 'onnx_models'
    os.makedirs(output_dir, exist_ok=True)
    
    max_kpts = 100
    
    print("=" * 60)
    print("Exporting Descriptor Sampler to ONNX")
    print("=" * 60)
    
    # Create model
    print("\n1. Creating sampler model...")
    sampler = DescriptorSamplerONNX('M64', max_keypoints=max_kpts).to(device).eval()
    
    # Example inputs
    feat1 = torch.randn(1, 240, 320, 16, device=device)
    feat2 = torch.randn(1, 60, 80, 32, device=device)
    feat3 = torch.randn(1, 15, 20, 48, device=device)
    kpts = torch.rand(max_kpts, 2, device=device) * torch.tensor([640, 480], device=device)
    n_valid = torch.tensor([50], device=device, dtype=torch.int64)
    
    print("2. Testing forward pass...")
    with torch.no_grad():
        desc = sampler(feat1, feat2, feat3, kpts, n_valid)
    print(f"   Descriptors: {desc.shape}")
    
    print("\n3. Exporting to ONNX...")
    onnx_path = os.path.join(output_dir, 'clidd_sampler.onnx')
    
    torch.onnx.export(
        sampler,
        (feat1, feat2, feat3, kpts, n_valid),
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['feat1', 'feat2', 'feat3', 'keypoints', 'n_valid'],
        output_names=['descriptors'],
    )
    print(f"   Saved: {onnx_path}")
    print(f"   Size: {os.path.getsize(onnx_path) / 1024 / 1024:.2f} MB")
    
    # Verify
    print("\n4. Verifying with ONNX Runtime...")
    import onnxruntime as ort
    
    session = ort.InferenceSession(onnx_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    print(f"   Provider: {session.get_providers()[0]}")
    
    # Get actual input names from model
    input_names = [inp.name for inp in session.get_inputs()]
    print(f"   Model inputs: {input_names}")
    
    inputs = {
        'feat1': feat1.cpu().numpy(),
        'feat2': feat2.cpu().numpy(),
        'feat3': feat3.cpu().numpy(),
        'keypoints': kpts.cpu().numpy(),
    }
    # Only add n_valid if it's an input
    if 'n_valid' in input_names:
        inputs['n_valid'] = n_valid.cpu().numpy()
    
    outputs = session.run(None, inputs)
    
    desc_onnx = outputs[0]
    diff = np.abs(desc.cpu().numpy() - desc_onnx).max()
    print(f"   Descriptor diff: {diff:.6e}")
    
    if diff < 1e-3:
        print("\n✓ Descriptor sampler export PASSED!")
    else:
        print(f"\n⚠ Descriptor diff larger than expected: {diff:.4e}")


if __name__ == '__main__':
    export_descriptor_sampler()
