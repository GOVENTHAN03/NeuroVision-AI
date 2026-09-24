#!/usr/bin/env python
"""Explore 3D-R2N2 repository structure"""

import os

def list_files(path, level=0, max_depth=3):
    if level > max_depth:
        return
    
    for item in os.listdir(path):
        full_path = os.path.join(path, item)
        indent = "  " * level
        if os.path.isdir(full_path):
            print(f"{indent}[DIR] {item}/")
            list_files(full_path, level + 1, max_depth)
        else:
            print(f"{indent}[FILE] {item}")

print("3D-R2N2-PyTorch Repository Structure:")
print("=" * 60)
list_files("C:/Users/venth/NeuroVision AI/3D-R2N2-PyTorch")