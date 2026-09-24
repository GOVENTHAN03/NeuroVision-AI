#!/usr/bin/env python
"""Explore Transfusion structure for NeuroVision AI integration"""

import re

with open('C:/Users/venth/NeuroVision AI/transfusion-pytorch/transfusion_pytorch/transfusion.py', 'r') as f:
    content = f.read()

# Find the Transfusion class definition
class_pattern = r'class Transfusion\(.*?\):\s*\n(.*?)(?=\n\S|\Z)'
match = re.search(class_pattern, content, re.DOTALL)

if match:
    print("Transfusion Class Definition:")
    print("=" * 60)
    print(f"Inherits from: Module")
    print()
    
    class_body = match.group(1)
    # Split into methods
    method_pattern = r'(    def \w+\(.*?\):\s*\n.*?)(?=\n    def|\n\S|\Z)'
    methods = re.findall(method_pattern, class_body, re.DOTALL)
    
    print(f"Number of methods: {len(methods)}")
    print()
    
    # Print all method signatures
    for i, method in enumerate(methods):
        lines = method.strip().split('\n')
        signature = lines[0]
        print(f"{i+1}. {signature}")
    
    print()
    
    # Analyze class structure
    print("Class Structure Analysis:")
    print("-" * 40)
    
    # Find important attributes/methods
    important_attrs = ['forward', 'compute_loss', 'configure_optimizers', 'training_step', 'validation_step']
    for attr in important_attrs:
        if f'def {attr}(' in class_body:
            print(f"✓ Has {attr} method")
        else:
            print(f"✗ Missing {attr} method")
    
    # Check for specific patterns
    if 'def forward(' in class_body:
        print("✓ Has forward method (core model method)")
    
    if 'optimizer' in class_body.lower():
        print("✓ Contains optimizer configuration")
    
    if 'nn.Module' in class_body or 'torch.nn' in class_body:
        print("✓ Uses PyTorch nn.Module")
        
    # Check what imports are needed
    print("\nRequired imports for Transfusion:")
    print("-" * 40)
    import_pattern = r'import\s+(\w+)'
    imports = re.findall(import_pattern, content[:5000])  # Search in first 5000 chars
    for imp in sorted(list(set(imports))):
        print(f"- {imp}")
        
else:
    print("Could not find Transfusion class definition")