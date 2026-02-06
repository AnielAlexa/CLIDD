"""
CLIDD Keypoint Detection - Python Implementation
Runs M64 model on image2.png and image3.png (resized to 640x480)
Saves keypoint locations to JSON file
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import json
import os

from model.model import Model


class CLIDDInference(nn.Module):
    """CLIDD model for keypoint detection without descriptor sampling"""
    
    cfgs = {
        'M64': {'c1': 16, 'c2': 32, 'c3': 48, 'r1': 1, 'r2': 1, 'r3': 1, 'cdesc': 64, 'cdetect': 8, 'M': 16, 'max_offset': 128},
    }
    
    def __init__(self, cfg, top_k=4096, radius=2, score_thresh=-5):
        super().__init__()
        self.top_k = top_k
        self.radius = radius
        self.score_thresh = score_thresh
        
        # Load model
        self.model = Model(**self.cfgs[cfg])
        weights_path = f'./weights/{cfg}.pth'
        self.model.load_state_dict(torch.load(weights_path, map_location='cpu'))
        self.model.eval()
        
        if radius > 0:
            self.mp = nn.MaxPool2d(radius * 2 + 1, 1, radius)
    
    @torch.inference_mode()
    def forward(self, x):
        """
        Args:
            x: Input image tensor [B, 3, H, W] in range [0, 1]
        Returns:
            Dictionary with keypoints, scores, and raw score map
        """
        B, _, oH, oW = x.shape
        
        # Ensure dimensions are divisible by 32
        nH = oH // 32 * 32
        nW = oW // 32 * 32
        
        if oW != nW or oH != nH:
            x = F.interpolate(x, (nH, nW), mode='bilinear', align_corners=True)
        
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # Get raw outputs from backbone
        raw_desc, raw_detect = self.model(x)
        
        # Non-maximum suppression
        if self.radius > 0:
            detect1 = raw_detect == self.mp(raw_detect)
        else:
            detect1 = torch.ones_like(raw_detect, dtype=torch.bool)
        
        # Exclude border pixels
        detect1[..., :, :4] = False
        detect1[..., :, -4:] = False
        detect1[..., :4, :] = False
        detect1[..., -4:, :] = False
        
        # Score thresholding
        detect2 = raw_detect > self.score_thresh
        detect = torch.logical_and(detect1, detect2)[:, 0]
        
        # Get keypoint coordinates
        H = torch.arange(detect.shape[-2], dtype=x.dtype, device=x.device)
        W = torch.arange(detect.shape[-1], dtype=x.dtype, device=x.device)
        H, W = torch.meshgrid(H, W, indexing='ij')
        ind = torch.stack([W, H], dim=-1)
        
        results = []
        for b in range(B):
            kpts = ind[detect[b]]
            scores = raw_detect[b, 0, detect[b]]
            
            # Top-k selection
            if self.top_k is not None and scores.shape[0] > self.top_k:
                score_sorted, idx = scores.topk(self.top_k)
                scores = score_sorted
                kpts = kpts[idx]
            
            # Scale keypoints back to original resolution
            scale_x = oW / nW
            scale_y = oH / nH
            kpts_scaled = kpts.clone().float()
            kpts_scaled[:, 0] *= scale_x
            kpts_scaled[:, 1] *= scale_y
            
            results.append({
                'keypoints': kpts_scaled.cpu().numpy(),
                'scores': scores.cpu().numpy(),
                'score_map': raw_detect[b, 0].cpu().numpy()
            })
        
        return results


def load_and_preprocess_image(image_path, target_size=(640, 480)):
    """Load image and preprocess for model input"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Resize to target size (W, H)
    img_resized = cv2.resize(img, target_size)
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    # Convert to tensor [1, 3, H, W] normalized to [0, 1]
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    
    return img_resized, img_tensor


def visualize_keypoints(image, keypoints, scores, output_path):
    """Draw keypoints on image and save"""
    img_vis = image.copy()
    
    # Normalize scores for coloring
    if len(scores) > 0:
        score_min, score_max = scores.min(), scores.max()
        scores_norm = (scores - score_min) / (score_max - score_min + 1e-6)
    
    # Draw keypoints
    for i, (kpt, score) in enumerate(zip(keypoints, scores)):
        x, y = int(kpt[0]), int(kpt[1])
        # Color based on score (blue=low, red=high)
        color = (int(255 * (1 - scores_norm[i])), 0, int(255 * scores_norm[i]))
        cv2.circle(img_vis, (x, y), 3, color, -1)
    
    cv2.imwrite(output_path, img_vis)
    print(f"Saved visualization: {output_path}")
    return img_vis


def save_keypoints_json(keypoints_data, output_path):
    """Save keypoints to JSON file"""
    # Convert numpy arrays to lists for JSON serialization
    json_data = {}
    for img_name, data in keypoints_data.items():
        json_data[img_name] = {
            'keypoints': data['keypoints'].tolist(),
            'scores': data['scores'].tolist(),
            'num_keypoints': len(data['keypoints'])
        }
    
    with open(output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"Saved keypoints to: {output_path}")


def main():
    # Configuration
    model_cfg = 'M64'
    target_size = (640, 480)  # (W, H)
    top_k = 50
    
    # Image paths
    image_paths = [
        'image2.png',
        'image3.png'
    ]
    
    # Output directory
    output_dir = 'python_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print(f"Loading CLIDD model with config: {model_cfg}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = CLIDDInference(model_cfg, top_k=top_k)
    model = model.to(device)
    model.eval()
    
    # Store all keypoints data
    all_keypoints = {}
    
    # Process each image
    for img_path in image_paths:
        print(f"\nProcessing: {img_path}")
        
        # Load and preprocess
        img_resized, img_tensor = load_and_preprocess_image(img_path, target_size)
        img_tensor = img_tensor.to(device)
        
        # Run inference
        results = model(img_tensor)
        result = results[0]
        
        keypoints = result['keypoints']
        scores = result['scores']
        
        print(f"  Detected {len(keypoints)} keypoints")
        print(f"  Score range: [{scores.min():.3f}, {scores.max():.3f}]")
        
        # Store results
        img_name = os.path.basename(img_path)
        all_keypoints[img_name] = {
            'keypoints': keypoints,
            'scores': scores
        }
        
        # Save visualization
        vis_path = os.path.join(output_dir, f'{os.path.splitext(img_name)[0]}_keypoints.png')
        visualize_keypoints(img_resized, keypoints, scores, vis_path)
        
        # Save score map
        score_map = result['score_map']
        score_map_vis = ((score_map - score_map.min()) / (score_map.max() - score_map.min() + 1e-6) * 255).astype(np.uint8)
        score_map_colored = cv2.applyColorMap(score_map_vis, cv2.COLORMAP_JET)
        score_map_path = os.path.join(output_dir, f'{os.path.splitext(img_name)[0]}_scoremap.png')
        cv2.imwrite(score_map_path, score_map_colored)
        print(f"  Saved score map: {score_map_path}")
    
    # Save all keypoints to JSON
    json_path = os.path.join(output_dir, 'keypoints.json')
    save_keypoints_json(all_keypoints, json_path)
    
    print(f"\n=== Python inference complete ===")
    print(f"Results saved to: {output_dir}/")


if __name__ == '__main__':
    main()
