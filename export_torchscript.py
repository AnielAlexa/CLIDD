"""
Export CLIDD backbone to TorchScript for C++ inference.
The backbone outputs the score map, and post-processing is done in C++.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os

from model.model import Model


class CLIDDBackbone(nn.Module):
    """
    CLIDD Backbone for TorchScript export.
    Outputs the score map for keypoint detection.
    Post-processing (NMS, thresholding, top-k) done in C++.
    """
    
    cfgs = {
        'M64': {'c1': 16, 'c2': 32, 'c3': 48, 'r1': 1, 'r2': 1, 'r3': 1, 'cdesc': 64, 'cdetect': 8, 'M': 16, 'max_offset': 128},
    }
    
    def __init__(self, cfg):
        super().__init__()
        
        # Load backbone model
        params = self.cfgs[cfg]
        self.model = Model(**params)
        
        weights_path = f'./weights/{cfg}.pth'
        self.model.load_state_dict(torch.load(weights_path, map_location='cpu'))
        self.model.eval()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input image tensor [B, 3, H, W] in range [0, 1]
               H and W must be divisible by 32
        Returns:
            score_map: [B, 1, H, W] - raw detection scores
        """
        # Get raw outputs from backbone
        raw_desc, raw_detect = self.model(x)
        
        # Return only score map for keypoint detection
        return raw_detect


def main():
    cfg = 'M64'
    output_dir = 'torchscript_models'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading CLIDD model with config: {cfg}")
    model = CLIDDBackbone(cfg)
    model.eval()
    
    # Create example input (640x480, must be divisible by 32)
    # 640 / 32 = 20, 480 / 32 = 15 - both good
    example_input = torch.randn(1, 3, 480, 640)
    
    print("Tracing model...")
    with torch.no_grad():
        traced_model = torch.jit.trace(model, example_input)
    
    # Test traced model
    print("Testing traced model...")
    with torch.no_grad():
        original_output = model(example_input)
        traced_output = traced_model(example_input)
    
    diff = (original_output - traced_output).abs().max().item()
    print(f"Max difference between original and traced: {diff:.2e}")
    
    if diff < 1e-5:
        print("✓ Traced model matches original!")
    else:
        print("⚠ Warning: Some numerical difference detected")
    
    # Save traced model
    output_path = os.path.join(output_dir, f'clidd_{cfg.lower()}_backbone.pt')
    traced_model.save(output_path)
    print(f"\nSaved TorchScript model to: {output_path}")
    
    # Print model info
    print(f"\nModel input shape: [B, 3, H, W] where H,W divisible by 32")
    print(f"Model output shape: [B, 1, H, W] (score map)")
    print(f"\nFor 640x480 input:")
    print(f"  Output shape: {traced_output.shape}")


if __name__ == '__main__':
    main()
