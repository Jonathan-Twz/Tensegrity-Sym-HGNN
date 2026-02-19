#!/usr/bin/env python3
"""
CNN testing script for evaluating the tensegrity contact detection CNN baseline model

Configuration:
- Modify TESTING_CONFIG dictionary to adjust test parameters
- Supports single file or multiple file testing
- Supports saving predictions and visualization
- Supports command line arguments to override config settings

Parameters:
- checkpoint_path: Path to model checkpoint
- data_files: Data file path (single file or list of files)
- sequence_length: Sequence length
- normalize: Whether to normalize data
- batch_size: Batch size
- save_predictions: Whether to save predictions
- output_dir: Output directory
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd

from contact_cnn import TensegrityCNN_Lightning, TensegrityCNNDataset


def decode_64_class(class_tensor: torch.Tensor) -> torch.Tensor:
    """
    Convert 64-class integer predictions to 6-bit binary representation
    
    Args:
        class_tensor: Shape (N,), each element is an integer from 0~63
    Returns:
        Binary representation, shape (N, 6), each row represents a 6-bit binary vector
    """
    digits = []
    for i in range(6):
        digit = (class_tensor // (2**(5 - i))) % 2
        digits.append(digit)
    return torch.stack(digits, dim=1)


def evaluate_cnn_model(
    checkpoint_path: str,
    data_file_paths,
    sequence_length: int = 100,
    normalize: bool = False,
    batch_size: int = 32,
    save_predictions: bool = False,
    output_dir: str = "results",
    num_samples_per_file: int = None
):
    """
    Evaluate CNN model
    
    Args:
        checkpoint_path: Model checkpoint path
        data_file_paths: Data file path(s), can be string (single file) or list (multiple files)
        sequence_length: Sequence length
        normalize: Whether to normalize data
        batch_size: Batch size
        save_predictions: Whether to save predictions
        output_dir: Output directory
        num_samples_per_file: Number of samples per file, None means use all samples
    
    Returns:
        Evaluation results dictionary
    """
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = TensegrityCNN_Lightning.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.freeze()
    model = model.to(device)
    
    # Create dataset (do not filter invalid labels during testing)
    print("Creating test dataset...")
    dataset = TensegrityCNNDataset(
        file_paths=data_file_paths,
        history_length=sequence_length,
        normalize=normalize,
        filter_invalid_labels=False,  # Do not filter invalid labels during testing
        num_samples_per_file=num_samples_per_file,
        random_seed=42
    )
    
    # Create dataloader
    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )
    
    print(f"Test dataset size: {len(dataset)}")
    
    # Perform prediction
    print("Predicting...")
    all_predictions = []
    all_labels = []
    all_predictions_64 = []
    all_labels_64 = []
    
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(test_loader):
            x = x.to(device)
            y = y.to(device)
            
            # Forward pass
            y_pred = model(x)
            
            # Convert to 64-class prediction
            y_pred_64 = torch.argmax(y_pred, dim=1)
            y_64 = model.classification_conversion_64_class_labels(y)
            
            # Convert to binary prediction
            y_pred_binary = model.classification_conversion_64_class_to_binary(y_pred)
            
            all_predictions.append(y_pred_binary.cpu())
            all_labels.append(y.cpu())
            all_predictions_64.append(y_pred_64.cpu())
            all_labels_64.append(y_64.cpu())
            
            if batch_idx % 10 == 0:
                print(f"Processing batch {batch_idx}/{len(test_loader)}")
    
    # Concatenate all predictions and labels
    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_predictions_64 = torch.cat(all_predictions_64, dim=0)
    all_labels_64 = torch.cat(all_labels_64, dim=0)
    
    print(f"Prediction complete, total samples: {len(all_predictions)}")
    
    # Compute metrics
    print("Computing evaluation metrics...")
    
    # Compute 64-class accuracy
    accuracy_64 = (all_predictions_64 == all_labels_64).float().mean().item()
    print(f"64-class accuracy: {accuracy_64:.4f}")
    
    # Compute accuracy and F1 score for each endcap
    endcap_metrics = {}
    for i in range(6):
        endcap_pred = all_predictions[:, i]
        endcap_true = all_labels[:, i]
        
        # Accuracy
        accuracy = (endcap_pred == endcap_true).float().mean().item()
        
        # F1 score
        tp = ((endcap_pred == 1) & (endcap_true == 1)).sum().item()
        fp = ((endcap_pred == 1) & (endcap_true == 0)).sum().item()
        fn = ((endcap_pred == 0) & (endcap_true == 1)).sum().item()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        endcap_metrics[f'endcap_{i}'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        print(f"Endcap {i}: Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
    
    # Compute average metrics
    avg_accuracy = np.mean([endcap_metrics[f'endcap_{i}']['accuracy'] for i in range(6)])
    avg_f1 = np.mean([endcap_metrics[f'endcap_{i}']['f1'] for i in range(6)])
    
    print(f"\nAverage Accuracy: {avg_accuracy:.4f}")
    print(f"Average F1 Score: {avg_f1:.4f}")
    
    # Create confusion matrix
    print("Generating confusion matrix...")
    cm = confusion_matrix(all_labels_64.numpy(), all_predictions_64.numpy())
    
    # Save results
    if save_predictions:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save predictions
        torch.save(all_predictions, output_path / "predictions.pt")
        torch.save(all_labels, output_path / "labels.pt")
        torch.save(all_predictions_64, output_path / "predictions_64.pt")
        torch.save(all_labels_64, output_path / "labels_64.pt")
        
        # Save metrics
        metrics_df = pd.DataFrame(endcap_metrics).T
        metrics_df.to_csv(output_path / "endcap_metrics.csv")
        
        # Save overall metrics
        overall_metrics = {
            'accuracy_64': accuracy_64,
            'avg_accuracy': avg_accuracy,
            'avg_f1': avg_f1
        }
        pd.DataFrame([overall_metrics]).to_csv(output_path / "overall_metrics.csv", index=False)
        
        # Save confusion matrix
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('64-Class Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(output_path / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Results saved to: {output_path}")
    
    # Return evaluation results
    results = {
        'accuracy_64': accuracy_64,
        'avg_accuracy': avg_accuracy,
        'avg_f1': avg_f1,
        'endcap_metrics': endcap_metrics,
        'confusion_matrix': cm
    }
    
    return results


# =============================================================================
# Test Configuration - Modify parameters here
# =============================================================================
TESTING_CONFIG = {
    # Model and Data Parameters
    "checkpoint_path": "checkpoints/electric-frog-19/epoch=47-val_CE_loss=0.12012.ckpt", # Required: Model checkpoint path
    "data_files": [
        "../data/imu-tendon-contact-100hz-mix-clean-1.txt",
        "../data/imu-tendon-contact-100hz-mix-clean-2.txt",
        "../data/imu-tendon-contact-100hz-mix-clean-3.txt"
        # "../data/imu-tendon-contact-100hz-BL-largeturn.txt",
        # "../data/imu-tendon-contact-100hz-BR-largeturn.txt",
        # "../data/imu-tendon-contact-100hz-FL-largeturn.txt",
        # "../data/imu-tendon-contact-100hz-FR-largeturn.txt",
    ],  # Can be a single file path or a list of file paths
    "sequence_length": 100,
    "normalize": True,
    "num_samples_per_file": None,  # Number of samples per file, None means use all samples
    
    # Testing Parameters
    "batch_size": 1024,
    "save_predictions": False,  # Whether to save predictions
    "output_dir": "results",   # Output directory
    
    # Visualization Parameters
    "save_plots": True,         # Whether to save plots
    "plot_confusion_matrix": True,  # Whether to plot confusion matrix
    "plot_metrics": True,       # Whether to plot metrics charts
}


def main():
    # Read default parameters from config
    config = TESTING_CONFIG.copy()
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Test Tensegrity CNN Baseline Model")
    parser.add_argument("--checkpoint_path", type=str, default=config["checkpoint_path"],
                       help="Model checkpoint path")
    parser.add_argument("--data_files", type=str, nargs='+', default=config["data_files"],
                       help="Data file paths (can specify multiple files)")
    parser.add_argument("--sequence_length", type=int, default=config["sequence_length"],
                       help="Sequence length")
    parser.add_argument("--normalize", action="store_true", default=config["normalize"],
                       help="Normalize data")
    parser.add_argument("--batch_size", type=int, default=config["batch_size"],
                       help="Batch size")
    parser.add_argument("--save_predictions", action="store_true", default=config["save_predictions"],
                       help="Save predictions")
    parser.add_argument("--output_dir", type=str, default=config["output_dir"],
                       help="Output directory")
    parser.add_argument("--use_config", action="store_true",
                       help="Use config file parameters (ignore command line arguments)")
    
    args = parser.parse_args()
    
    # If using config mode, use config parameters
    if args.use_config:
        if config["checkpoint_path"] is None:
            print("Error: checkpoint_path not set in config!")
            print("Please set checkpoint_path in TESTING_CONFIG or use command line arguments")
            return
        
        # Use config parameters
        checkpoint_path = config["checkpoint_path"]
        data_files = config["data_files"]
        sequence_length = config["sequence_length"]
        normalize = config["normalize"]
        batch_size = config["batch_size"]
        save_predictions = config["save_predictions"]
        output_dir = config["output_dir"]
        
        print("=" * 60)
        print("Testing using config parameters")
        print("=" * 60)
    else:
        # Use command line arguments
        checkpoint_path = args.checkpoint_path
        data_files = args.data_files
        sequence_length = args.sequence_length
        normalize = args.normalize
        batch_size = args.batch_size
        save_predictions = args.save_predictions
        output_dir = args.output_dir
        
        print("=" * 60)
        print("Testing using command line arguments")
        print("=" * 60)
    
    print("Test Configuration:")
    print(f"  Checkpoint Path: {checkpoint_path}")
    print(f"  Data Files: {data_files}")
    print(f"  Sequence Length: {sequence_length}")
    print(f"  Normalize: {normalize}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Save Predictions: {save_predictions}")
    print(f"  Output Directory: {output_dir}")
    print("=" * 60)
    
    results = evaluate_cnn_model(
        checkpoint_path=checkpoint_path,
        data_file_paths=data_files,
        sequence_length=sequence_length,
        normalize=normalize,
        batch_size=batch_size,
        save_predictions=save_predictions,
        output_dir=output_dir,
        num_samples_per_file=config["num_samples_per_file"] if args.use_config else None
    )
    
    print("\nEvaluation Complete!")
    print(f"64-class Accuracy: {results['accuracy_64']:.4f}")
    print(f"Average Accuracy: {results['avg_accuracy']:.4f}")
    print(f"Average F1 Score: {results['avg_f1']:.4f}")


if __name__ == "__main__":
    main()
