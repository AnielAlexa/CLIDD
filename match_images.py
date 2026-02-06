"""
CLIDD Keypoint Matching - Match image2.png and image3.png
Uses the full CLIDD model with descriptor extraction and matching.
"""

import torch
import numpy as np
import cv2
import os

from clidd import CLIDD


def draw_matches(img1, img2, kpts1, kpts2, idxs1, idxs2):
    """Draw matches between two images"""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Create output image
    out = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    out[:h1, :w1] = img1
    out[:h2, w1:w1+w2] = img2
    
    # Draw matches
    colors = []
    for i in range(len(idxs1)):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        colors.append(color)
    
    for i, (i1, i2) in enumerate(zip(idxs1, idxs2)):
        pt1 = (int(kpts1[i1, 0]), int(kpts1[i1, 1]))
        pt2 = (int(kpts2[i2, 0]) + w1, int(kpts2[i2, 1]))
        cv2.line(out, pt1, pt2, colors[i], 1, cv2.LINE_AA)
        cv2.circle(out, pt1, 4, colors[i], -1)
        cv2.circle(out, pt2, 4, colors[i], -1)
    
    # Add text
    cv2.putText(out, f'Matches: {len(idxs1)}', (20, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return out


def main():
    print("=" * 60)
    print("CLIDD Keypoint Matching: image2.png <-> image3.png")
    print("=" * 60)
    
    # Configuration
    model_cfg = 'M64'
    target_size = (640, 480)
    top_k = 50  # Match with current setting
    beta = 20  # Matching temperature
    
    # Load images
    img1 = cv2.imread('image2.png')
    img2 = cv2.imread('image3.png')
    
    img1 = cv2.resize(img1, target_size)
    img2 = cv2.resize(img2, target_size)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load CLIDD model with descriptor extraction
    print(f"\nLoading CLIDD model: {model_cfg}")
    model = CLIDD(model_cfg, top_k=top_k, radius=2)
    model = model.to(device).eval()
    
    # Process image 1
    print("\nProcessing image2.png...")
    img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    tensor1 = torch.from_numpy(img1_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor1 = tensor1.to(device)
    
    with torch.no_grad():
        result1 = model(tensor1)[0]
    
    kpts1 = result1['keypoints'].cpu().numpy()
    desc1 = result1['descriptors']
    scores1 = result1['scores'].cpu().numpy()
    print(f"  Keypoints: {len(kpts1)}")
    print(f"  Descriptors shape: {desc1.shape}")
    
    # Process image 2
    print("\nProcessing image3.png...")
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    tensor2 = torch.from_numpy(img2_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor2 = tensor2.to(device)
    
    with torch.no_grad():
        result2 = model(tensor2)[0]
    
    kpts2 = result2['keypoints'].cpu().numpy()
    desc2 = result2['descriptors']
    scores2 = result2['scores'].cpu().numpy()
    print(f"  Keypoints: {len(kpts2)}")
    print(f"  Descriptors shape: {desc2.shape}")
    
    # Match descriptors using CLIDD matching
    print(f"\nMatching with beta={beta}...")
    idxs1, idxs2 = model.match(desc1, desc2, beta=beta)
    print(f"  Found {len(idxs1)} matches")
    
    if len(idxs1) > 0:
        # Matched keypoints
        matched_kpts1 = kpts1[idxs1]
        matched_kpts2 = kpts2[idxs2]
        
        print(f"\n  First 5 matches (x1, y1) <-> (x2, y2):")
        for i in range(min(5, len(idxs1))):
            p1 = matched_kpts1[i]
            p2 = matched_kpts2[i]
            print(f"    ({p1[0]:.1f}, {p1[1]:.1f}) <-> ({p2[0]:.1f}, {p2[1]:.1f})")
        
        # Compute homography if enough matches
        if len(idxs1) >= 4:
            H, mask = cv2.findHomography(matched_kpts1, matched_kpts2, cv2.USAC_MAGSAC, 3.0)
            inliers = mask.sum() if mask is not None else 0
            print(f"\n  Homography inliers: {inliers}/{len(idxs1)}")
        
        # Draw matches
        match_vis = draw_matches(img1, img2, kpts1, kpts2, idxs1, idxs2)
        
        # Save result
        output_dir = 'matching_output'
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'matches_image2_image3.png')
        cv2.imwrite(output_path, match_vis)
        print(f"\nSaved match visualization: {output_path}")
    else:
        print("  No matches found!")
    
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
