# Ported Kaggle CNN (ResNet50V2 Base)

This is the flagship 99% accuracy model ported from the Kaggle brain tumor classification dataset.
It uses a ResNet50V2 backend.

## Structure
- `model.py`: Implements the `TumorClassifier` interface for integration into the main FastAPI backend.
- `train.py`: Standalone script to train the model from scratch.
- `dataset.py`: Defines the dataloaders for the Kaggle dataset.
- `config.yaml`: Training hyperparameters.

## How to Train Manually

1. Open `config.yaml` and verify the `dataset_path` points to your downloaded dataset.
2. Run the training script:
   ```bash
   python train.py
   ```
3. To test if everything runs without waiting for 30 epochs:
   ```bash
   python train.py --dry-run
   ```

The best model weights will be saved automatically to `../../weights/saved_models/ResNet50V2_model.h5`.
