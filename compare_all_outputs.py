"""
Compare TensorRT, LibTorch C++, and PyTorch keypoint outputs.
Validates that all three implementations produce consistent results.
"""

import json
import numpy as np
from scipy.spatial.distance import cdist

def load_keypoints(json_path):
    """Load keypoints from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)

def compare_pair(kpts1, kpts2, name1, name2, img_name, tolerance_px=1.0):
    """Compare two keypoint sets."""
    print(f"\n{name1} vs {name2} - {img_name}")
    print("-" * 60)
    
    pts1 = np.array(kpts1['keypoints'])
    pts2 = np.array(kpts2['keypoints'])
    scores1 = np.array(kpts1['scores'])
    scores2 = np.array(kpts2['scores'])
    
    print(f"  {name1}: {len(pts1)} keypoints, scores [{scores1.min():.3f}, {scores1.max():.3f}]")
    print(f"  {name2}: {len(pts2)} keypoints, scores [{scores2.min():.3f}, {scores2.max():.3f}]")
    
    if len(pts1) == 0 or len(pts2) == 0:
        print("  ⚠ One or both sets are empty")
        return False
    
    # Find matches
    dists = cdist(pts1, pts2)
    min_dists = dists.min(axis=1)
    
    exact = (min_dists < 0.5).sum()
    close = (min_dists < tolerance_px).sum()
    
    match_pct = 100 * close / len(pts1)
    
    print(f"  Matches <{tolerance_px}px: {close}/{len(pts1)} ({match_pct:.1f}%)")
    print(f"  Avg distance: {min_dists.mean():.3f}px")
    
    if match_pct >= 95:
        print(f"  ✓ EXCELLENT ({match_pct:.1f}%)")
        return True
    elif match_pct >= 85:
        print(f"  ✓ GOOD ({match_pct:.1f}%)")
        return True
    else:
        print(f"  ⚠ Only {match_pct:.1f}% match")
        return False

def main():
    print("="*70)
    print("CLIDD: TensorRT vs LibTorch vs PyTorch Validation")
    print("="*70)
    
    # Load all outputs
    try:
        py_data = load_keypoints('python_output/keypoints.json')
        print("\n✓ Loaded PyTorch outputs")
    except FileNotFoundError:
        print("\n⚠ PyTorch outputs not found (run: python3 run_python_inference.py)")
        py_data = None
    
    try:
        cpp_data = load_keypoints('cpp_output/keypoints.json')
        print("✓ Loaded LibTorch C++ outputs")
    except FileNotFoundError:
        print("⚠ LibTorch outputs not found (run: cd cpp/build && ./clidd_inference)")
        cpp_data = None
    
    try:
        trt_data = load_keypoints('tensorrt_output/keypoints.json')
        print("✓ Loaded TensorRT outputs")
    except FileNotFoundError:
        print("⚠ TensorRT outputs not found (run: cd cpp/build && ./clidd_tensorrt)")
        trt_data = None
    
    if not trt_data:
        print("\nERROR: TensorRT outputs required for comparison")
        return False
    
    all_good = True
    
    # Compare all pairs
    for img_name in trt_data.keys():
        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print('='*70)
        
        # TensorRT vs PyTorch
        if py_data and img_name in py_data:
            result = compare_pair(trt_data[img_name], py_data[img_name], 
                                "TensorRT", "PyTorch", img_name)
            all_good = all_good and result
        
        # TensorRT vs LibTorch
        if cpp_data and img_name in cpp_data:
            result = compare_pair(trt_data[img_name], cpp_data[img_name], 
                                "TensorRT", "LibTorch", img_name)
            all_good = all_good and result
        
        # PyTorch vs LibTorch (for reference)
        if py_data and cpp_data and img_name in py_data and img_name in cpp_data:
            result = compare_pair(py_data[img_name], cpp_data[img_name], 
                                "PyTorch", "LibTorch", img_name)
            # Don't fail on this comparison, just informational
    
    # Final summary
    print(f"\n{'='*70}")
    if all_good:
        print("✓✓✓ VALIDATION PASSED ✓✓✓")
        print("TensorRT outputs match other implementations!")
    else:
        print("⚠⚠⚠ SOME DIFFERENCES DETECTED ⚠⚠⚠")
        print("Review comparison details above")
    print('='*70)
    
    return all_good

if __name__ == '__main__':
    import sys
    success = main()
    sys.exit(0 if success else 1)
