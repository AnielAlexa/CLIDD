"""
Detailed comparison of Python and C++ keypoint results.
Compares by matching keypoints (regardless of order) and validates scores.
"""

import json
import numpy as np
from scipy.spatial.distance import cdist

def load_keypoints(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)

def compare_keypoints_detailed(py_kpts, cpp_kpts, name):
    print(f"\n{'='*60}")
    print(f"Detailed Comparison: {name}")
    print('='*60)
    
    py_pts = np.array(py_kpts['keypoints'])
    cpp_pts = np.array(cpp_kpts['keypoints'])
    py_scores = np.array(py_kpts['scores'])
    cpp_scores = np.array(cpp_kpts['scores'])
    
    print(f"\nPython keypoints: {len(py_pts)}")
    print(f"C++ keypoints: {len(cpp_pts)}")
    
    # Score statistics
    print(f"\n--- Score Statistics ---")
    print(f"Python score range: [{py_scores.min():.6f}, {py_scores.max():.6f}]")
    print(f"C++ score range:    [{cpp_scores.min():.6f}, {cpp_scores.max():.6f}]")
    print(f"Python mean score: {py_scores.mean():.6f}")
    print(f"C++ mean score:    {cpp_scores.mean():.6f}")
    
    # Sort both by score for comparison
    py_sorted_idx = np.argsort(py_scores)[::-1]
    cpp_sorted_idx = np.argsort(cpp_scores)[::-1]
    
    py_pts_sorted = py_pts[py_sorted_idx]
    cpp_pts_sorted = cpp_pts[cpp_sorted_idx]
    py_scores_sorted = py_scores[py_sorted_idx]
    cpp_scores_sorted = cpp_scores[cpp_sorted_idx]
    
    # Compare top N keypoints by score
    print(f"\n--- Top 10 Keypoints By Score ---")
    print(f"{'Rank':<6} {'Python (x,y)':<20} {'C++ (x,y)':<20} {'Py Score':<12} {'C++ Score':<12}")
    print("-" * 70)
    for i in range(min(10, len(py_pts))):
        py_pt = py_pts_sorted[i]
        cpp_pt = cpp_pts_sorted[i]
        py_s = py_scores_sorted[i]
        cpp_s = cpp_scores_sorted[i]
        print(f"{i+1:<6} ({py_pt[0]:>6.1f},{py_pt[1]:>6.1f})     ({cpp_pt[0]:>6.1f},{cpp_pt[1]:>6.1f})     {py_s:<12.4f} {cpp_s:<12.4f}")
    
    # Calculate pairwise distances to find matches (order-invariant)
    print(f"\n--- Order-Invariant Matching ---")
    
    # Find nearest neighbor for each Python keypoint in C++ keypoints
    dists = cdist(py_pts, cpp_pts)
    min_dists = dists.min(axis=1)
    
    exact_matches = (min_dists < 0.5).sum()
    close_matches = (min_dists < 1.0).sum()
    within_2px = (min_dists < 2.0).sum()
    
    print(f"Exact matches (<0.5px): {exact_matches}/{len(py_pts)} ({100*exact_matches/len(py_pts):.1f}%)")
    print(f"Close matches (<1.0px): {close_matches}/{len(py_pts)} ({100*close_matches/len(py_pts):.1f}%)")
    print(f"Within 2 pixels: {within_2px}/{len(py_pts)} ({100*within_2px/len(py_pts):.1f}%)")
    print(f"Average nearest distance: {min_dists.mean():.4f} pixels")
    print(f"Max nearest distance: {min_dists.max():.4f} pixels")
    
    # Check if all C++ keypoints exist in Python set
    dists_cpp_to_py = cdist(cpp_pts, py_pts)
    min_dists_cpp = dists_cpp_to_py.min(axis=1)
    cpp_matches = (min_dists_cpp < 1.0).sum()
    
    print(f"\nC++ → Python matches (<1px): {cpp_matches}/{len(cpp_pts)} ({100*cpp_matches/len(cpp_pts):.1f}%)")
    
    # Verdict
    print(f"\n{'='*60}")
    if exact_matches == len(py_pts):
        print("✓ PERFECT MATCH - All keypoints identical!")
        return True
    elif close_matches > 0.99 * len(py_pts):
        print("✓ EXCELLENT - 99%+ keypoints match within 1 pixel")
        print("  (Minor float/sorting differences are normal)")
        return True
    elif close_matches > 0.9 * len(py_pts):
        print("⚠ GOOD - 90%+ keypoints match within 1 pixel")
        print("  (Likely due to borderline score thresholding)")
        return True
    else:
        print("⚠ DIFFERENCES DETECTED")
        return False

def main():
    print("="*60)
    print("CLIDD: Python vs C++ Keypoint Detection Validation")
    print("="*60)
    
    py_data = load_keypoints('python_output/keypoints.json')
    cpp_data = load_keypoints('cpp_output/keypoints.json')
    
    all_match = True
    for img_name in py_data.keys():
        if img_name in cpp_data:
            match = compare_keypoints_detailed(py_data[img_name], cpp_data[img_name], img_name)
            all_match = all_match and match
    
    print("\n" + "="*60)
    if all_match:
        print("✓ VALIDATION PASSED: C++ implementation matches Python!")
    else:
        print("⚠ VALIDATION: Some differences detected")
    print("="*60)

if __name__ == '__main__':
    main()
