"""
Export CLIDD to ONNX format.
Step 3 of TensorRT export pipeline.
"""

import torch
import torch.onnx
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from clidd_exportable import CLIDDExportable


class CLIDDONNXWrapper(torch.nn.Module):
    """
    Wrapper for ONNX export with fixed output shapes.
    ONNX doesn't handle dynamic outputs well, so we pad to max_keypoints.
    """
    def __init__(self, model: CLIDDExportable, max_keypoints: int = 100):
        super().__init__()
        self.model = model
        self.max_keypoints = max_keypoints
        self.cdesc = model.cdesc
    
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [1, 3, 480, 640] input image
            
        Returns:
            kpts: [max_keypoints, 2] padded keypoints
            scores: [max_keypoints] padded scores  
            descriptors: [max_keypoints, 64] padded descriptors
            n_valid: [1] number of valid keypoints
        """
        kpts, scores, desc = self.model(x)
        n_valid = kpts.size(0)
        
        # Pad to fixed size
        kpts_padded = torch.zeros(self.max_keypoints, 2, device=x.device, dtype=x.dtype)
        scores_padded = torch.zeros(self.max_keypoints, device=x.device, dtype=x.dtype)
        desc_padded = torch.zeros(self.max_keypoints, self.cdesc, device=x.device, dtype=x.dtype)
        
        if n_valid > 0:
            n = min(n_valid, self.max_keypoints)
            kpts_padded[:n] = kpts[:n]
            scores_padded[:n] = scores[:n]
            desc_padded[:n] = desc[:n]
        
        return kpts_padded, scores_padded, desc_padded, torch.tensor([n_valid], device=x.device, dtype=torch.int64)


def export_onnx():
    """Export CLIDD to ONNX format."""
    device = torch.device('cuda')
    output_dir = 'onnx_models'
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Exporting CLIDD to ONNX")
    print("=" * 60)
    
    # Create model
    print("\n1. Loading model...")
    base_model = CLIDDExportable('M64', top_k=50, radius=2, score_thresh=-5)
    model = CLIDDONNXWrapper(base_model, max_keypoints=100)
    model = model.to(device).eval()
    
    # Create example input
    print("2. Creating example input...")
    example_input = torch.randn(1, 3, 480, 640, device=device)
    
    # Test forward pass
    print("3. Testing forward pass...")
    with torch.no_grad():
        kpts, scores, desc, n_valid = model(example_input)
    print(f"   Keypoints: {kpts.shape}, n_valid: {n_valid.item()}")
    print(f"   Scores: {scores.shape}")
    print(f"   Descriptors: {desc.shape}")
    
    # Export to ONNX
    print("\n4. Exporting to ONNX...")
    onnx_path = os.path.join(output_dir, 'clidd_m64.onnx')
    
    torch.onnx.export(
        model,
        example_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['image'],
        output_names=['keypoints', 'scores', 'descriptors', 'n_valid'],
        dynamic_axes={
            'image': {0: 'batch'},  # Allow variable batch (though we use 1)
        }
    )
    print(f"   Saved: {onnx_path}")
    print(f"   Size: {os.path.getsize(onnx_path) / 1024 / 1024:.2f} MB")
    
    # Verify with ONNX Runtime
    print("\n5. Verifying with ONNX Runtime...")
    try:
        import onnxruntime as ort
        
        # Create session
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(onnx_path, providers=providers)
        
        print(f"   Provider: {session.get_providers()[0]}")
        
        # Run inference
        input_numpy = example_input.cpu().numpy()
        outputs = session.run(None, {'image': input_numpy})
        
        kpts_onnx = outputs[0]
        scores_onnx = outputs[1]
        desc_onnx = outputs[2]
        n_valid_onnx = outputs[3]
        
        print(f"   ONNX n_valid: {n_valid_onnx[0]}")
        
        # Compare with PyTorch
        kpts_torch = kpts.cpu().numpy()
        scores_torch = scores.cpu().numpy()
        desc_torch = desc.cpu().numpy()
        n_valid_torch = n_valid.cpu().numpy()
        
        n = int(n_valid_torch[0])
        diff_kpts = np.abs(kpts_torch[:n] - kpts_onnx[:n]).max()
        diff_scores = np.abs(scores_torch[:n] - scores_onnx[:n]).max()
        diff_desc = np.abs(desc_torch[:n] - desc_onnx[:n]).max()
        
        print(f"\n   Comparison (first {n} keypoints):")
        print(f"   Keypoint diff: {diff_kpts:.6f}")
        print(f"   Score diff: {diff_scores:.6f}")
        print(f"   Descriptor diff: {diff_desc:.6f}")
        
        if diff_desc < 1e-4:
            print("\n✓ ONNX export PASSED - outputs match PyTorch!")
            return True
        else:
            print(f"\n⚠ ONNX outputs differ from PyTorch (max diff: {diff_desc:.4e})")
            return False
            
    except ImportError:
        print("   ⚠ onnxruntime not installed, skipping verification")
        print("   Install with: pip install onnxruntime-gpu")
        return None


if __name__ == '__main__':
    export_onnx()
