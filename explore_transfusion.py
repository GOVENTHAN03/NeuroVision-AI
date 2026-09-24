#!/usr/bin/env python
"""Explore Transfusion structure from transfusion.py"""

import re

with open('C:/Users/venth/NeuroVision AI/transfusion-pytorch/transfusion_pytorch/transfusion.py', 'r') as f:
    content = f.read()

# Find Transfusion class definitions
pattern = r'class (\w+)(?:\s*\([^)]+\))?:'
matches = re.findall(pattern, content)

transfusion_classes = [m for m in matches if m != 'TorchTyping']

print("Transfusion-PyTorch Class Definitions:")
print("=" * 60)
for cls in transfusion_classes:
    print(f"- {cls}")

print(f"\nTotal Transfusion classes found: {len(transfusion_classes)}")
print()

# Find main model class (likely Transfusion)
main_class = None
for cls in transfusion_classes:
    if cls.lower() in ['transfusion', 'transfusionpytorch']:
        main_class = cls
        break

if not main_class:
    # Try to find a class that might be the main model
    main_class = 'TransfusionModel' if 'TransfusionModel' in transfusion_classes else transfusion_classes[0]

print(f"Main class: {main_class}")
print()

# Get file info
import os
file_size = os.path.getsize('C:/Users/venth/NeuroVision AI/transfusion-pytorch/transfusion_pytorch/transfusion.py')
print(f"File size: {file_size:,} bytes ({file_size/1024/1024:.1f} MB)")