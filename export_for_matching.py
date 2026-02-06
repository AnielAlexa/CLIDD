"""
Export CLIDD full model for C++ matching.
Try different export approaches:
1. TorchScript trace the full forward + sample
2. If that fails, export with bilinear sampling fallback
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os

from model.model import Model


class CLIDDFullModel(nn.Module):
    """
    Complete CLIDD model: image -> keypoints + descriptors
    """
    cfgs = {
        'M64': {'c1': 16, 'c2': 32, 'c3': 48, 'r1': 1, 'r2': 1, 'r3': 1, 'cdesc': 64, 'cdetect': 8, 'M': 16, 'max_offset': 128},
    }
    
    def __init__(self, cfg, top_k=50, radius=2, score_thresh=-5):
        super().__init__()
        self.model = Model(**self.cfgs[cfg])
        self.model.load_state_dict(torch.load(f'./weights/{cfg}.pth', map_location='cpu', weights_only=True))
        self.model.eval()
        
        self.top_k = top_k
        self.radius = radius
        self.score_thresh = score_thresh
        self.mp = nn.MaxPool2d(radius * 2 + 1, 1, radius)
        
        # Descriptor dimension
        params = self.cfgs[cfg]
        self.c_total = params['c1'] + params['c2'] + params['c3']
        self.cdesc = params['cdesc']
        
    def extract_keypoints(self, score_map: torch.Tensor):
        """Extract keypoints from score map"""
        H = score_map.shape[2]
        W = score_map.shape[3]
        
        # NMS
        detect1 = score_map == self.mp(score_map)
        
        # Exclude borders
        detect1[:, :, :4, :] = False
        detect1[:, :, -4:, :] = False
        detect1[:, :, :, :4] = False
        detect1[:, :, :, -4:] = False
        
        # Score threshold
        detect2 = score_map > self.score_thresh
        detect = (detect1 & detect2).squeeze(0).squeeze(0)  # [H, W]
        
        # Get coordinates
        indices = detect.nonzero()  # [N, 2] - (y, x)
        if indices.shape[0] == 0:
            return torch.zeros(0, 2), torch.zeros(0)
        
        # Get scores
        y_idx = indices[:, 0]
        x_idx = indices[:, 1]
        scores = score_map[0, 0, y_idx, x_idx]
        
        # Top-k
        if indices.shape[0] > self.top_k:
            top_scores, top_idx = scores.topk(self.top_k)
            indices = indices[top_idx]
            scores = top_scores
        
        # Convert to (x, y) format
        kpts = torch.stack([indices[:, 1].float(), indices[:, 0].float()], dim=1)
        
        return kpts, scores
    
    def sample_descriptors_bilinear(self, feat1, feat2, feat3, kpts):
        """
        Sample descriptors using bilinear interpolation.
        This is a simplified version (deformable sampling is complex).
        """
        if kpts.shape[0] == 0:
            return torch.zeros(0, self.cdesc, device=feat1.device, dtype=feat1.dtype)
        
        # Get image dimensions
        H = feat1.shape[2] * 2
        W = feat1.shape[3] * 2
        
        # Normalize keypoints to [-1, 1]
        kpts_norm = kpts.clone()
        kpts_norm[:, 0] = (kpts[:, 0] / (W - 1)) * 2 - 1
        kpts_norm[:, 1] = (kpts[:, 1] / (H - 1)) * 2 - 1
        
        # Grid: [1, N, 1, 2]
        grid = kpts_norm.unsqueeze(0).unsqueeze(2)
        
        # Sample from each level
        s1 = F.grid_sample(feat1, grid, mode='bilinear', align_corners=True)
        s2 = F.grid_sample(feat2, grid, mode='bilinear', align_corners=True)
        s3 = F.grid_sample(feat3, grid, mode='bilinear', align_corners=True)
        
        # Reshape from [1, C, N, 1] to [N, C]
        s1 = s1.squeeze(0).squeeze(-1).t()
        s2 = s2.squeeze(0).squeeze(-1).t()
        s3 = s3.squeeze(0).squeeze(-1).t()
        
        # Concatenate
        features = torch.cat([s1, s2, s3], dim=1)  # [N, c_total]
        
        # Use DCN and post_conv weights for projection if available
        # For now, simple L2 normalize (truncate to cdesc if needed)
        # This is a simplification - real CLIDD uses learned deformable offsets
        desc = features[:, :self.cdesc]
        desc = F.normalize(desc, p=2, dim=1)
        
        return desc
    
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [1, 3, H, W] image tensor
            
        Returns:
            kpts: [N, 2] keypoint (x, y) coordinates
            scores: [N] keypoint scores
            descriptors: [N, cdesc] descriptors
        """
        # Get features and score map
        raw_desc, raw_detect = self.model(x)
        
        # Extract keypoints from score map
        kpts, scores = self.extract_keypoints(raw_detect)
        
        # Sample descriptors
        if kpts.shape[0] > 0:
            desc = self.sample_descriptors_bilinear(raw_desc[0], raw_desc[1], raw_desc[2], kpts)
        else:
            desc = torch.zeros(0, self.cdesc, device=x.device, dtype=x.dtype)
        
        return kpts, scores, desc


def main():
    cfg = 'M64'
    output_dir = 'torchscript_models'
    os.makedirs(output_dir, exist_ok=True)
    
    print("Creating CLIDD Full Model for C++ export...")
    model = CLIDDFullModel(cfg, top_k=50, radius=2, score_thresh=-5)
    model.eval()
    
    # Test forward
    example_input = torch.randn(1, 3, 480, 640)
    with torch.no_grad():
        kpts, scores, desc = model(example_input)
    
    print(f"  Keypoints: {kpts.shape}")
    print(f"  Scores: {scores.shape}")
    print(f"  Descriptors: {desc.shape}")
    
    # Try to script the model
    print("\nAttempting TorchScript export...")
    try:
        with torch.no_grad():
            scripted_model = torch.jit.script(model)
        output_path = os.path.join(output_dir, 'clidd_m64_full.pt')
        scripted_model.save(output_path)
        print(f"✓ Saved scripted model: {output_path}")
    except Exception as e:
        print(f"Script failed: {e}")
        print("\nTrying trace instead...")
        try:
            with torch.no_grad():
                traced_model = torch.jit.trace(model, example_input)
            output_path = os.path.join(output_dir, 'clidd_m64_full.pt')
            traced_model.save(output_path)
            print(f"✓ Saved traced model: {output_path}")
        except Exception as e2:
            print(f"Trace also failed: {e2}")
            return
    
    # Verify
    print("\nVerifying exported model...")
    loaded = torch.jit.load(os.path.join(output_dir, 'clidd_m64_full.pt'))
    with torch.no_grad():
        kpts2, scores2, desc2 = loaded(example_input)
    
    print(f"  Keypoints match: {torch.allclose(kpts, kpts2)}")
    print(f"  Scores match: {torch.allclose(scores, scores2)}")
    print(f"  Descriptors match: {torch.allclose(desc, desc2)}")
    
    print("\n=== Export complete ===")


if __name__ == '__main__':
    main()
