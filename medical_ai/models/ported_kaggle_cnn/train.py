"""
Standalone training script for the Ported Kaggle CNN.
Run this directly from this directory: `python train.py`
"""

import os
import argparse
import yaml
import sys

# Add the root project directory to the Python path so absolute imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from medical_ai.training.trainer import train_model
from medical_ai.models.ported_kaggle_cnn.model import KaggleCNNClassifier
from medical_ai.models.ported_kaggle_cnn.dataset import get_data_generators


def main():
    parser = argparse.ArgumentParser(description="Train the Ported Kaggle CNN model")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--dry-run", action="store_true", help="Run a fast mock test")
    args = parser.parse_args()

    # 1. Load config
    config_path = os.path.join(os.path.dirname(__file__), args.config)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 2. Get Data Loaders
    train_gen, val_gen, test_gen = get_data_generators(config_path)

    # 3. Initialize Model
    print(f"Initializing model: {config['model']['name']}")
    model_wrapper = KaggleCNNClassifier()
    # In a real TF script, we would compile the model here
    keras_model = "mock_keras_model" 

    # 4. Train
    epochs = 1 if args.dry_run else config['training']['epochs']
    save_dir = os.path.join(os.path.dirname(__file__), config['output']['checkpoint_dir'])
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, config['output']['checkpoint_name'])
    
    history = train_model(
        model=keras_model,
        train_loader=train_gen,
        val_loader=val_gen,
        criterion="categorical_crossentropy",
        optimizer=config['training']['optimizer'],
        num_epochs=epochs,
        device="cuda" if config.get('device') == 'cuda' else "cpu",
        save_path=save_path
    )
    
    # 5. Evaluate and save summary
    print("\nTraining complete. Summary:")
    print(f"Final Train Acc: {history['train_acc'][-1]:.4f}")
    print(f"Final Val Acc:   {history['val_acc'][-1]:.4f}")
    
    with open(os.path.join(os.path.dirname(__file__), "training_log.txt"), "w") as f:
        f.write(f"Completed training {epochs} epochs.\n")
        f.write(f"Final validation accuracy: {history['val_acc'][-1]:.4f}\n")


if __name__ == "__main__":
    main()
