#!/usr/bin/env python3
"""
CNN training script for training the tensegrity contact detection CNN baseline model

Usage:
1. Run directly: python train_cnn.py
2. Modify the TRAINING_CONFIG dictionary to adjust training settings
3. No command line arguments required

Configuration:
- data_file: Path to data file
- sequence_length: Sequence length (time steps)
- normalize: Whether to normalize data
- batch_size: Batch size
- optimizer: Optimizer type ("adam" or "sgd")
- lr: Learning rate
- epochs: Number of training epochs
- seed: Random seed
- devices: Number of devices
- train_split/val_split/test_split: Dataset split ratios
- disable_logger: Whether to disable wandb logging
- project_name: wandb project name
- early_stopping: Whether to enable early stopping
- checkpoint_path: Checkpoint path (for resuming training)
- testing_mode: Testing mode (fast test)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch_geometric.profile import count_parameters
import pytorch_lightning as L
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
import numpy as np
from pathlib import Path
import names
import argparse

from contact_cnn import TensegrityCNN_Lightning, TensegrityCNNDataset


def train_cnn_model(
    data_file_paths,
    testing_mode: bool = False,
    disable_logger: bool = False,
    logger_project_name: str = "tensegrity-cnn-baseline",
    batch_size: int = 32,
    optimizer: str = "adam",
    lr: float = 0.001,
    epochs: int = 50,
    sequence_length: int = 100,
    normalize: bool = False,
    seed: int = 42,
    devices: int = 1,
    early_stopping: bool = True,
    checkpoint_path: str = None,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_samples_per_file: int = None,
    use_augmentation: bool = False
):
    """
    Train CNN model for tensegrity contact detection
    
    Args:
        data_file_paths: Data file path(s), can be string (single file) or list (multiple files)
        testing_mode: Whether to enable testing mode (limit batches and epochs)
        disable_logger: Whether to disable logging
        logger_project_name: wandb project name
        batch_size: Batch size
        optimizer: Optimizer type
        lr: Learning rate
        epochs: Number of training epochs
        sequence_length: Sequence length
        normalize: Whether to normalize data
        seed: Random seed
        devices: Number of devices
        early_stopping: Whether to enable early stopping
        checkpoint_path: Checkpoint path
        train_split: Training set ratio
        val_split: Validation set ratio
        test_split: Test set ratio
        num_samples_per_file: Number of samples per file, None means use all samples
        use_augmentation: Whether to use symmetry data augmentation
    
    Returns:
        path_to_save: Path where the model is saved
    """
    
    # Set random seed
    seed_everything(seed, workers=True)
    
    # Ensure previous wandb run (if exists) is finished
    import wandb
    if wandb.run is not None:
        wandb.finish()
    
    # Set testing mode parameters
    limit_train_batches = None
    limit_val_batches = None
    limit_test_batches = None
    num_workers = 4
    persistent_workers = True
    
    if testing_mode:
        limit_train_batches = 10
        limit_val_batches = 5
        limit_test_batches = 5
        num_workers = 1
        persistent_workers = False
    
    # Set data type
    torch.set_default_dtype(torch.float32)
    
    # Create dataset
    print("Loading dataset...")
    dataset = TensegrityCNNDataset(
        file_paths=data_file_paths,
        history_length=sequence_length,
        normalize=normalize,
        filter_invalid_labels=True,  # Filter invalid labels during training
        num_samples_per_file=num_samples_per_file,
        random_seed=seed,
        use_augmentation=use_augmentation
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Split dataset
    train_size = int(train_split * len(dataset))
    val_size = int(val_split * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    # If test_split is 0, ensure test_size is also 0
    if test_split == 0:
        test_size = 0
        val_size = len(dataset) - train_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    print(f"Train set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    print(f"Test set size: {len(test_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    # Create model
    model = TensegrityCNN_Lightning(
        input_channels=27,  # 18 IMU + 9 tendon lengths
        sequence_length=sequence_length,
        num_classes=64,
        optimizer=optimizer,
        lr=lr
    )
    
    # Count model parameters
    model_parameters = count_parameters(model.model)
    print(f"Model parameters: {model_parameters}")
    
    # Create logger
    wandb_logger = False
    path_to_save = None
    
    if not disable_logger:
        if logger_project_name is None:
            raise ValueError("Need to define 'logger_project_name' if logging is enabled")
        
        wandb_logger = WandbLogger(project=logger_project_name)
        wandb_logger.watch(model, log="all")
        wandb_logger.experiment.config["batch_size"] = batch_size
        wandb_logger.experiment.config["normalize"] = normalize
        wandb_logger.experiment.config["num_parameters"] = model_parameters
        wandb_logger.experiment.config["seed"] = seed
        wandb_logger.experiment.config["sequence_length"] = sequence_length
        wandb_logger.experiment.config["optimizer"] = optimizer
        wandb_logger.experiment.config["lr"] = lr
        wandb_logger.experiment.config["epochs"] = epochs
        
        path_to_save = str(Path("checkpoints", wandb_logger.experiment.name))
    else:
        path_to_save = str(Path("checkpoints", "tensegrity_cnn_" + names.get_full_name()))
    
    # Set checkpoint callback
    monitor = "val_CE_loss"
    checkpoint_callback = ModelCheckpoint(
        dirpath=path_to_save,
        filename='{epoch}-{' + monitor + ':.5f}',
        save_top_k=5,
        mode='min',
        monitor=monitor
    )
    
    last_model_callback = ModelCheckpoint(
        dirpath=path_to_save,
        filename='last-{epoch}',
        save_top_k=1,
        mode='max',
        monitor="epoch"
    )
    
    # Set early stopping
    callbacks = [checkpoint_callback, last_model_callback]
    if early_stopping:
        callbacks.append(EarlyStopping(monitor=monitor, patience=10, mode='min'))
    
    # Set precision
    torch.set_float32_matmul_precision("medium")
    
    # Create trainer
    trainer = L.Trainer(
        default_root_dir=path_to_save,
        deterministic=True,  # Reproducibility
        devices=devices,
        accelerator="auto",
        max_epochs=epochs,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        limit_test_batches=limit_test_batches,
        check_val_every_n_epoch=1,
        enable_progress_bar=True,
        logger=wandb_logger,
        callbacks=callbacks
    )
    
    # Load from checkpoint (if provided)
    if checkpoint_path is not None:
        model = TensegrityCNN_Lightning.load_from_checkpoint(checkpoint_path)
        trainer.fit(model, train_loader, val_loader, ckpt_path=checkpoint_path)
    else:
        trainer.fit(model, train_loader, val_loader)
    
    # Test model (only if test set is not empty)
    if test_size > 0:
        trainer.test(model, dataloaders=test_loader, verbose=True)
    
    # Return best checkpoint file path
    best_ckpt_path = checkpoint_callback.best_model_path
    if best_ckpt_path:
        return best_ckpt_path
    else:
        # If no best model path, return last checkpoint
        return last_model_callback.best_model_path or path_to_save


# =============================================================================
# Training Configuration - Modify training parameters here
# =============================================================================
TRAINING_CONFIG = {
    # Data related parameters
    "data_files": [
        "../data/imu-tendon-contact-100hz-forward.txt",
        "../data/imu-tendon-contact-100hz-FR.txt",
        # "../data/imu-tendon-contact-100hz-BR.txt",
        "../data/imu-tendon-contact-100hz-FL.txt", 
        # "../data/imu-tendon-contact-100hz-BL.txt",
        # "../data/imu-tendon-contact-100hz-backward.txt"
        # "../data/imu-tendon-contact-100hz-mix-various-radius.txt",
    ],  # Can be single file path or list of file paths
    "sequence_length": 100,
    "normalize": True,
    "filter_invalid_labels": True,  # Filter invalid labels during training, set to False for testing
    "num_samples_per_file": 10000,  # Number of samples per file, None means use all samples
    "use_augmentation": True,  # Whether to use symmetry data augmentation
    
    # Training related parameters
    "batch_size": 1024,
    "optimizer": "adam",  # "adam" or "sgd"
    "lr": 0.001,
    "epochs": 50,
    "seed": 42,
    "devices": 1,
    
    # Dataset split
    "train_split": 0.85,
    "val_split": 0.15,
    "test_split": 0,
    
    # Logging and checkpoint
    "disable_logger": False,
    "project_name": "tensegrity-cnn-baseline",
    "early_stopping": True,
    "checkpoint_path": None,  # Set path if resuming training from checkpoint
    
    # Testing mode (for fast testing)
    "testing_mode": False,  # Set to True for fast testing
}

def main():
    # Check configuration
    config = TRAINING_CONFIG
    
    # Validate split ratios
    if abs(config["train_split"] + config["val_split"] + config["test_split"] - 1.0) > 1e-6:
        raise ValueError("Sum of train, val and test split ratios must be 1.0")
    
    print("=" * 60)
    print("Tensegrity CNN Baseline Model Training")
    print("=" * 60)
    print("Training Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 60)
    
    # Start training
    path_to_save = train_cnn_model(
        data_file_paths=config["data_files"],
        testing_mode=config["testing_mode"],
        disable_logger=config["disable_logger"],
        logger_project_name=config["project_name"],
        batch_size=config["batch_size"],
        optimizer=config["optimizer"],
        lr=config["lr"],
        epochs=config["epochs"],
        sequence_length=config["sequence_length"],
        normalize=config["normalize"],
        seed=config["seed"],
        devices=config["devices"],
        early_stopping=config["early_stopping"],
        checkpoint_path=config["checkpoint_path"],
        train_split=config["train_split"],
        val_split=config["val_split"],
        test_split=config["test_split"],
        num_samples_per_file=config["num_samples_per_file"],
        use_augmentation=config["use_augmentation"]
    )
    
    print("=" * 60)
    print(f"Training completed! Model saved at: {path_to_save}")
    print("=" * 60)


if __name__ == "__main__":
    main()
