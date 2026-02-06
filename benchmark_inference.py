"""
Simple benchmark comparison: Python vs C++ inference times
"""

import torch
import torch.nn.functional as F
import cv2
import time
import numpy as np

from model.model import Model


class CLIDDBackbone(torch.nn.Module):
    cfgs = {
        'M64': {'c1': 16, 'c2': 32, 'c3': 48, 'r1': 1, 'r2': 1, 'r3': 1, 'cdesc': 64, 'cdetect': 8, 'M': 16, 'max_offset': 128},
    }
    
    def __init__(self, cfg):
        super().__init__()
        self.model = Model(**self.cfgs[cfg])
        self.model.load_state_dict(torch.load(f'./weights/{cfg}.pth', map_location='cpu', weights_only=True))
        self.model.eval()
    
    @torch.inference_mode()
    def forward(self, x):
        raw_desc, raw_detect = self.model(x)
        return raw_detect


def main():
    print("=" * 60)
    print("CLIDD Inference Speed: Python Benchmark")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load image
    img = cv2.imread("image2.png")
    img = cv2.resize(img, (640, 480))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    img_tensor = img_tensor.to(device)
    
    # Load model
    print("\nLoading model...")
    model = CLIDDBackbone('M64').to(device).eval()
    
    # Warmup
    print("Warmup (10 runs)...")
    for _ in range(10):
        _ = model(img_tensor)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    
    # Benchmark
    print("Benchmarking (100 runs)...")
    times = []
    for _ in range(100):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        _ = model(img_tensor)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    print(f"\n--- Python Results (100 runs) ---")
    print(f"  Mean: {np.mean(times):.2f} ms")
    print(f"  Std:  {np.std(times):.2f} ms")
    print(f"  Min:  {np.min(times):.2f} ms")
    print(f"  Max:  {np.max(times):.2f} ms")
    
    print("\n" + "=" * 60)
    print("SUMMARY COMPARISON")
    print("=" * 60)
    py_mean = np.mean(times)
    cpp_mean = 1.42  # From C++ output above (average of 1.49 and 1.35)
    
    print(f"  Python: {py_mean:.2f} ms")
    print(f"  C++:    {cpp_mean:.2f} ms")
    
    ratio = py_mean / cpp_mean
    if ratio > 1:
        print(f"\n  → C++ is {ratio:.2f}x faster than Python")
    else:
        print(f"\n  → Python is {1/ratio:.2f}x faster than C++")
    print("=" * 60)


if __name__ == '__main__':
    main()
