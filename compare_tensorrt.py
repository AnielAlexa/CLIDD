"""
Compare TensorRT inference results with Python PyTorch implementation.

This script validates that the TensorRT C++ implementation produces
keypoints that match the Python PyTorch version within acceptable tolerances.
"""

import json
import numpy as np
from scipy.spatial.distance import cdist
import sys

def load_keypoints(json_path):
    """Load keypoints from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)

def compare_keypoints(py_kpts, trt_kpts, name, tolerance_px=1.0):
    """
    Compare keypoints between Python PyTorch and TensorRT implementations.
    
    Args:
        py_kpts: Python PyTorch keypoints
        trt_kpts: TensorRT keypoints
        name: Image name for reporting
        tolerance_px: Maximum pixel distance to consider a match
        
    Returns:
        True if comparison passes, False otherwise
    """
    print(f"\n{'='*70}")
    print(f"Comparing: {name}")
    print('='*70)
    
    py_pts = np.array(py_kpts['keypoints'])
    trt_pts = np.array(trt_kpts['keypoints'])
    py_scores = np.array(py_kpts['scores'])
    trt_scores = np.array(trt_kpts['scores'])
    
    print(f"\nKeypoint counts:")
    print(f"  Python:    {len(py_pts)}")
    print(f"  TensorRT:  {len(trt_pts)}")
    
    # Score statistics
    print(f"\nScore ranges:")
    print(f"  Python:    [{py_scores.min():.6f}, {py_scores.max():.6f}]")
    print(f"  TensorRT:  [{trt_scores.min():.6f}, {trt_scores.max():.6f}]")
    
    # Find matches between keypoint sets (order-invariant)
    if len(py_pts) == 0 or len(trt_pts) == 0:
        print("\n⚠ One or both keypoint sets are empty")
        return False
    
    # Calculate pairwise distances
    dists = cdist(py_pts, trt_pts)
    min_dists = dists.min(axis=1)
    
    # Count matches at different thresholds
    exact_matches = (min_dists < 0.5).sum()
    close_matches = (min_dists < tolerance_px).sum()
    within_2px = (min_dists < 2.0).sum()
    
    print(f"\nMatching statistics (Python → TensorRT):")
    print(f"  Exact matches (<0.5px):  {exact_matches}/{len(py_pts)} ({100*exact_matches/len(py_pts):.1f}%)")
    print(f"  Close matches (<{tolerance_px}px): {close_matches}/{len(py_pts)} ({100*close_matches/len(py_pts):.1f}%)")
    print(f"  Within 2px:              {within_2px}/{len(py_pts)} ({100*within_2px/len(py_pts):.1f}%)")
    print(f"  Avg nearest distance:    {min_dists.mean():.4f} px")
    print(f"  Max nearest distance:    {min_dists.max():.4f} px")
    
    # Check reverse (TensorRT → Python)
    dists_rev = cdist(trt_pts, py_pts)
    min_dists_rev = dists_rev.min(axis=1)
    trt_to_py_matches = (min_dists_rev < tolerance_px).sum()
    
    print(f"\nReverse matching (TensorRT → Python):")
    print(f"  Matches (<{tolerance_px}px):  {trt_to_py_matches}/{len(trt_pts)} ({100*trt_to_py_matches/len(trt_pts):.1f}%)")
    
    # Compare top-10 keypoints by score
    print(f"\nTop-10 keypoints (sorted by score):")
    py_sorted_idx = np.argsort(py_scores)[::-1]
    trt_sorted_idx = np.argsort(trt_scores)[::-1]
    
    print(f"{'Rank':<6} {'Python (x,y)':<20} {'TensorRT (x,y)':<20} {'Py Score':<12} {'TRT Score':<12}")
    print("-" * 80)
    for i in range(min(10, len(py_pts), len(trt_pts))):
        py_pt = py_pts[py_sorted_idx[i]]
        trt_pt = trt_pts[trt_sorted_idx[i]]
        py_s = py_scores[py_sorted_idx[i]]
        trt_s = trt_scores[trt_sorted_idx[i]]
        print(f"{i+1:<6} ({py_pt[0]:>6.1f},{py_pt[1]:>6.1f})     ({trt_pt[0]:>6.1f},{trt_pt[1]:>6.1f})     "
              f"{py_s:<12.4f} {trt_s:<12.4f}")
    
    # Verdict
    print(f"\n{'='*70}")
    
    # More lenient thresholds for TensorRT (FP16 can introduce small differences)
    if close_matches >= 0.95 * len(py_pts):
        print("✓ EXCELLENT - 95%+ keypoints match within tolerance")
        print("  TensorRT implementation is numerically consistent with PyTorch")
        return True
    elif close_matches >= 0.85 * len(py_pts):
        print("✓ GOOD - 85%+ keypoints match within tolerance")
        print("  Minor differences likely due to FP16 precision")
        return True
    else:
        print("⚠ SIGNIFICANT DIFFERENCES DETECTED")
        print(f"  Only {100*close_matches/len(py_pts):.1f}% of keypoints match")
        print("  This may indicate a bug in the TensorRT implementation")
        return False

def main():
    print("="*70)
    print("CLIDD: Python PyTorch vs TensorRT Validation")
    print("="*70)
    
    # Load keypoints
    try:
        py_data = load_keypoints('python_output/keypoints.json')
        print("\n✓ Loaded Python PyTorch keypoints")
    except FileNotFoundError:
        print("\n⚠ Python keypoints not found!")
        print("  Run: python3 run_python_inference.py")
        return False
    
    try:
        trt_data = load_keypoints('tensorrt_output/keypoints.json')
        print("✓ Loaded TensorRT keypoints")
    except FileNotFoundError:
        print("\n⚠ TensorRT keypoints not found!")
        print("  Build and run: cd cpp/build && ./clidd_tensorrt")
        return False
    
    # Compare all images
    all_match = True
    for img_name in py_data.keys():
        if img_name in trt_data:
            match = compare_keypoints(py_data[img_name], trt_data[img_name], img_name)
            all_match = all_match and match
        else:
            print(f"\n⚠ Image not found in TensorRT output: {img_name}")
            all_match = False
    
    # Final summary
    print("\n" + "="*70)
    if all_match:
        print("✓✓✓ VALIDATION PASSED ✓✓✓")
        print("TensorRT implementation matches PyTorch within acceptable tolerances!")
    else:
        print("⚠⚠⚠ VALIDATION ISSUES DETECTED ⚠⚠⚠")
        print("Review the comparison details above")
    print("="*70)
    
    return all_match

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
