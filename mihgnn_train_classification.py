import hgnn_dataset_prev as dataset
from pathlib import Path
from torch_geometric.loader import DataLoader
import numpy as np
import torch
from mihgnn_helper import train_model, evaluate_model, predict, check_model

def main():
    np.random.seed(42)
    # ================================= CHANGE THESE ===================================
    model_type = 'heterogeneous_gnn'
    num_layers = 8
    hidden_size = 128
    # ==================================================================================
    # Set model parameters
    history_length = 100
    normalize = True

    # Initialize the Training/Validation datasets
    # file_paths = ["data/imu-tendon-contact-100hz-mix-various-radius.txt"]
    # file_paths = ["data/imu-tendon-contact-100hz-FL-largeturn.txt"]
    file_paths = ["./data/imu-tendon-contact-100hz-forward.txt",
                  "./data/imu-tendon-contact-100hz-FR.txt",
                  "./data/imu-tendon-contact-100hz-BR.txt",
                  "./data/imu-tendon-contact-100hz-FL.txt", 
                  "./data/imu-tendon-contact-100hz-BL.txt",
                  "./data/imu-tendon-contact-100hz-backward.txt"
                  # "./data/imu-tendon-contact-100hz-mix-various-radius.txt",
             ]
    # num_samples_per_file = 30000
    # datasets = []
    # for fp in file_paths:
    #     ds = dataset.DatasetGNN(file_path=fp, history_length=history_length, normalize=normalize)
    #     total_samples = len(ds)
    #     if total_samples < num_samples_per_file:
    #         raise ValueError(f"Not enough samples in file {fp}: only {total_samples} samples, required at least {num_samples_per_file}.")
    #     # Random select
    #     # all_indices = list(range(total_samples))
    #     # selected_indices = np.random.choice(all_indices, num_samples_per_file, replace=False)
    #     # Select in order
    #     selected_indices = list(range(num_samples_per_file))
    #     ds_subset = torch.utils.data.Subset(ds, selected_indices)
    #     datasets.append(ds_subset)
    # data = torch.utils.data.ConcatDataset(datasets)

    datasets = [dataset.DatasetGNN(file_path=fp, history_length=history_length, normalize=normalize) for fp in file_paths]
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
    # 30000 samples
    # BL-large
    # 0.4218, F1: 0.7654
    # BR-large
    # 0.4680, F1: 0.7962
    # FL-large
    # 0.4009, F1: 0.7273
    # FR-large
    # 0.4756, F1: 0.7982
    # 0.4416
    # checkpoint_path = "checkpoints/decent-wind-85/epoch=36-val_CE_loss=0.12419.ckpt"

    # All samples
    # BL-large
    # 0.7454, F1: 0.9152
    # BR-large
    # 0.6008, F1: 0.8476
    # FL-large
    # 0.6737, F1: 0.8768
    # FR-large
    # 0.7773, F1: 0.9182
    # checkpoint_path = "checkpoints/laced-dragon-86/epoch=18-val_CE_loss=0.03638.ckpt"

    train_model(train_dataset, val_dataset, test_dataset, normalize, num_layers=num_layers, hidden_size=hidden_size, 
                logger_project_name="mi_hgnn", batch_size=1024, regression=False, lr=0.0002, epochs=50, 
                seed=0, devices=1, early_stopping=True)
    
    # pred, labels = predict(checkpoint_path, train_dataset, "data/test_predictions_1.pt", "data/test_labels_1.pt")
    
    # pred, labels, acc, f1_s0, f1_s1, f1_s2, f1_s3, f1_s4, f1_s5, endcaps_avg_f1 = evaluate_model(checkpoint_path, train_dataset)
    # print(pred.shape)
    # print(labels.shape)
    # print(acc)
    # print(endcaps_avg_f1)

    # check_model(checkpoint_path)
    
    

if __name__ == "__main__":

    main()