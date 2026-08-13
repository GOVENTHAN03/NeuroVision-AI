import os

dirs = [
    "configs",
    "configs/model",
    "configs/data",
    "configs/training",
    "datasets",
    "preprocessing",
    "augmentation",
    "foundation_models",
    "foundation_models/encoders",
    "segmentation",
    "classification",
    "detection",
    "radiomics",
    "feature_extractors",
    "losses",
    "metrics",
    "training",
    "validation",
    "evaluation",
    "inference",
    "reports",
    "database",
    "backend",
    "frontend",
    "saved_models",
    "weights",
    "logs",
    "tests",
    "docker",
    "scripts",
    "docs",
    "core",
    "utils"
]

base = "medical_ai"
for d in dirs:
    path = os.path.join(base, d)
    os.makedirs(path, exist_ok=True)
    # create __init__.py for python packages
    if not d in ["docs", "docker", "scripts", "logs", "weights", "saved_models", "database", "configs", "configs/model", "configs/data", "configs/training"]:
        init_file = os.path.join(path, "__init__.py")
        if not os.path.exists(init_file):
            with open(init_file, "w") as f:
                f.write(f'"""\n{os.path.basename(path)} module for medical_ai.\n"""\n')

# Root init
if not os.path.exists(os.path.join(base, "__init__.py")):
    with open(os.path.join(base, "__init__.py"), "w") as f:
        f.write('"""\nMedical AI Foundation Model Core Package.\n"""\n')

print("Directory structure successfully created.")
