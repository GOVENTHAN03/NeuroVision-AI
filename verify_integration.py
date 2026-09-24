#!/usr/bin/env python
"""Verify XRay-Vision model integration"""

from medical_ai.models.registry import list_available_models, get_model_class

print("XRay-Vision Model Integration Status")
print("=" * 50)

# Check available models
available_models = list_available_models()
print(f"Available models: {list_available_models()}")

# Verify each model
models_to_check = [
    'xray_vision', 
    'ported_kaggle_cnn',
    'resnet50', 
    'chexnet',
    'efficientnet_b0',
    'swin_unetr',
    'vqgan_3d',
    'transfusion',
    'instant3d_codes',
    'nnunet',
    '3dunet'
]

print("\nDetailed model verification:")
for model_name in models_to_check:
    try:
        cls = get_model_class(model_name)
        instance = cls()
        print(f"[OK] {model_name}: {cls.__name__} - {instance.classes}")
    except Exception as e:
        print(f"[FAIL] {model_name}: ERROR - {e}")

print("\nIntegration complete!")
