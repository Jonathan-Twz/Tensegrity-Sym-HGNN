import hgnn_dataset as dataset
from pathlib import Path
from torch_geometric.loader import DataLoader
import numpy as np
import torch
from hgnn_symmetry_helper import train_model, evaluate_model, predict, check_model
import argparse

def main(args):
    test_mode = args.test
    np.random.seed(42)
    # ================================= CHANGE THESE ===================================
    model_type = 'heterogeneous_gnn'
    num_layers = args.num_layers # default 8
    hidden_size = 128
    # ==================================================================================
    # Set model parameters
    history_length = args.history_length
    normalize = True

    # ===================== Acceleration / Performance Config =====================
    # You can tweak these to trade off speed vs. determinism/repro stability.
    # For a first faster run, leave as-is. To probe max batch size, set
    # large_batch_auto_scale = True (will attempt exponential growth until OOM).
    pin_memory = True
    prefetch_factor = 6
    dataloader_workers = 8   # Adjust based on CPU cores (rule of thumb: 2-4 per GPU)
    compile_model = False    # Set True for longer runs (PyTorch 2.x) to JIT/compile
    compile_mode = "default" # Options: 'default', 'reduce-overhead', 'max-autotune'
    profile_throughput = True
    large_batch_auto_scale = False
    deterministic = False    # Set True only if exact repeatability required
    use_bce_loss = True      # Use BCEWithLogits for multi-label contact states

    print("=== Training/Testing Configuration ===")
    print(f"Model: {model_type} | Layers: {num_layers} | Hidden: {hidden_size}")
    print(f"History Length: {history_length} | Normalize: {normalize}")
    print("Acceleration:")
    print(f"  pin_memory={pin_memory}, prefetch_factor={prefetch_factor}, workers={dataloader_workers}")
    print(f"  precision=FP32, compile={compile_model} ({compile_mode})")
    print(f"  profile_throughput={profile_throughput}, auto_scale_batch={large_batch_auto_scale}, deterministic={deterministic}")
    print(f"Loss: {'BCEWithLogits' if use_bce_loss else 'CrossEntropy'}")

    if not test_mode:
        # ==================== Training Datasets ====================    
        # file_paths = ["data/imu-tendon-contact-100hz-forward.txt", "data/imu-tendon-contact-100hz-FR.txt", 
        #         "data/imu-tendon-contact-100hz-BR.txt", "data/imu-tendon-contact-100hz-FL.txt",
        #         "data/imu-tendon-contact-100hz-BL.txt", "data/imu-tendon-contact-100hz-backward.txt"]
        file_paths = ["data/imu-tendon-contact-100hz-mix-various-radius.txt"]
        datasets = []
        
        # num_samples_per_file = 5000
        # for fp in file_paths:
        #     ds = dataset.DatasetGNN(file_path=fp, history_length=history_length, normalize=normalize)
        #     total_samples = len(ds)
        #     if total_samples < num_samples_per_file:
        #         raise ValueError(f"Insufficient samples in file {fp}: only {total_samples} samples, need at least {num_samples_per_file}.")
        #     # Random select
        #     all_indices = list(range(total_samples))
        #     selected_indices = np.random.choice(all_indices, num_samples_per_file, replace=False)
        #     # Select in order
        #     # selected_indices = list(range(num_samples_per_file))
        #     ds_subset = torch.utils.data.Subset(ds, selected_indices)
        #     datasets.append(ds_subset)
        # data = torch.utils.data.ConcatDataset(datasets)
        
        # using all data
        for fp in file_paths:
            ds = dataset.DatasetGNN(file_path=fp, history_length=history_length, normalize=normalize)
            print(f"Loaded dataset from {fp} with {len(ds)} samples.")
            datasets.append(ds)
        data = torch.utils.data.ConcatDataset(datasets)

        print("Total number of samples:", len(data))
        
        train_subsets = []
        val_subsets = []
        test_subsets = []
        total_len = data.__len__()
        
        indices = np.random.permutation(total_len)
        train_split = int(np.round(total_len * 0.85))
        val_split = int(np.round(total_len * 1.0))
        
        # Split indices
        train_indices = indices[:train_split]
        val_indices = indices[train_split:val_split]
        test_indices = indices[val_split:]
        train_subsets.append(torch.utils.data.Subset(data, train_indices))
        val_subsets.append(torch.utils.data.Subset(data, val_indices))
        test_subsets.append(torch.utils.data.Subset(data, test_indices))
        train_dataset = torch.utils.data.ConcatDataset(train_subsets)
        val_dataset = torch.utils.data.ConcatDataset(val_subsets)
        test_dataset = torch.utils.data.ConcatDataset(test_subsets)

        # Convert them to subsets
        train_dataset = torch.utils.data.Subset(train_dataset, np.arange(0, train_dataset.__len__()))
        val_dataset = torch.utils.data.Subset(val_dataset, np.arange(0, val_dataset.__len__()))
        test_dataset = torch.utils.data.Subset(test_dataset, np.arange(0, test_dataset.__len__()))

        # Train the model
        # Test 0

        # Test 1

        # Test 2

        # Test 3

        # Test 4

        # Test 5

        # Test 6
        # checkpoint_path = "checkpoints/noble-vortex-37/epoch=24-val_CE_loss=0.11076.ckpt"

        # Test 7

        # checkpoint_path = "checkpoints/vocal-snow-71/epoch=21-val_CE_loss=0.01989.ckpt"
        
        checkpoint_dir = train_model(
            train_dataset, val_dataset, test_dataset, normalize,
            num_layers=num_layers, hidden_size=hidden_size,
            logger_project_name="hgnn_symmetry_no_res", batch_size=2048,
            regression=False, lr=0.0003, epochs=30,
            seed=0, devices=1, early_stopping=True,
            use_bce_loss=use_bce_loss,
            # Acceleration params
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            dataloader_workers=dataloader_workers,
            compile_model=compile_model,
            compile_mode=compile_mode,
            profile_throughput=profile_throughput,
            large_batch_auto_scale=large_batch_auto_scale,
            deterministic=deterministic
        )

        print(f"Training complete. Checkpoints saved under: {checkpoint_dir}")
    
    else:
        # ============ Test dataset =============
        # file_paths = ["data/imu-tendon-contact-100hz-mix-clean-1.txt",
        #         "data/imu-tendon-contact-100hz-mix-clean-2.txt",
        #         "data/imu-tendon-contact-100hz-mix-clean-3.txt"]
        
        # result_1
        file_paths = [  "./data/imu-tendon-contact-100hz-BL-largeturn.txt",
                        "./data/imu-tendon-contact-100hz-BR-largeturn.txt",
                        "./data/imu-tendon-contact-100hz-FL-largeturn.txt",
                        "./data/imu-tendon-contact-100hz-FR-largeturn.txt"]

        checkpoint_path = args.checkpoint_path

        datasets = [dataset.DatasetGNN(file_path=fp, history_length=history_length, normalize=normalize) for fp in file_paths]
        data = torch.utils.data.ConcatDataset(datasets)
        # print("Total number of samples:", len(data))
        
        val_subsets = []
        test_subsets = []
        total_len = data.__len__()
        
        indices = np.random.permutation(total_len)
        # indices = np.random.permutation(100) # use 100 samples for quick test
        
        # Split indices
        test_indices = indices
        test_subsets.append(torch.utils.data.Subset(data, test_indices))
        test_dataset = torch.utils.data.ConcatDataset(test_subsets)

        # Convert them to subsets
        test_dataset = torch.utils.data.Subset(test_dataset, np.arange(0, test_dataset.__len__()))
        
        pred, labels, acc, f1_s0, f1_s1, f1_s2, f1_s3, f1_s4, f1_s5, endcaps_avg_f1 = evaluate_model(checkpoint_path, test_dataset)

        # print("pred.shape:     ", pred.shape)
        # print("labels.shape:   ", labels.shape)
        print("accuracy:       ", acc)
        print("endcaps_avg_f1: ", endcaps_avg_f1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HGNN Symmetry Training")
    parser.add_argument("--test", action="store_true", help="Whether to run in test mode")
    parser.add_argument("--num_layers", type=int, default=8, help="Number of GNN layers")
    parser.add_argument("--history_length", type=int, default=100, help="History length for dataset windowing")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        # default="checkpoints/leafy-dragon-7/epoch=25-val_CE_loss=0.03723.ckpt",
        default="checkpoints/restful-lake-17/epoch=24-val_CE_loss=0.00684.ckpt", # result_1 with Sym-HGNN full data trained
        help="Path to checkpoint used in --test mode"
    )
    args = parser.parse_args()
    main(args)