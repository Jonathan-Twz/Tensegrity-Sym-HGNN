import hgnn_dataset_aug as dataset_aug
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
    file_paths = ["data/imu-tendon-contact-100hz-FR-largeturn.txt"]

    # symmetry_ops = ["identity", "r", "r2", "f", "fr", "fr2"]
    # config_path = "models/tensegrity-symmetry-config.yaml"
    # num_samples_per_file = 30000

    # # Build a list of dataset subsets
    # ds_list = []
    # for fp in file_paths:
    #     # Load the original dataset for the file
    #     original_ds = dataset_aug.DatasetGNN(
    #         file_path=fp,
    #         history_length=history_length,
    #         normalize=normalize,
    #         symmetry_op="identity",  # symmetry_op doesn't matter here since we're just sampling indices
    #         config_path=config_path
    #     )
    #     total_samples = len(original_ds)
    #     if total_samples < num_samples_per_file:
    #         raise ValueError(f"File {fp} only has {total_samples} samples, but at least {num_samples_per_file} are required.")
        
    #     # Random sample 
    #     sampled_indices = np.random.choice(np.arange(total_samples), num_samples_per_file, replace=False)
    #     # Ordered sample
    #     # sampled_indices = np.arange(num_samples_per_file)
        
    #     # For each symmetry operator, create a new dataset instance using the same sampled indices
    #     for op in symmetry_ops:
    #         ds_aug = dataset_aug.DatasetGNN(
    #             file_path=fp,
    #             history_length=history_length,
    #             normalize=normalize,
    #             symmetry_op=op,
    #             config_path=config_path
    #         )
    #         ds_subset = torch.utils.data.Subset(ds_aug, sampled_indices)
    #         ds_list.append(ds_subset)

    # # Combine all subsets into a single training dataset
    # data = torch.utils.data.ConcatDataset(ds_list)

    datasets = [dataset.DatasetGNN(file_path=fp, history_length=history_length, normalize=normalize) for fp in file_paths]
    data = torch.utils.data.ConcatDataset(datasets)

    print("Total number of samples:", len(data))
    
    
    train_subsets = []
    val_subsets = []
    test_subsets = []
    total_len = data.__len__()
    indices = np.random.permutation(total_len)
    train_split = int(np.round(total_len * 1))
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

    # BL-large
    # 0.7756, F1: 0.9262
    # BR-large
    # 0.6360, F1: 0.8632
    # FL-large
    # 0.7062, F1: 0.8831
    # FR-large
    # 0.7494, F1: 0.9112
    # checkpoint_path = "checkpoints/crimson-dawn-24/epoch=14-val_CE_loss=0.00238.ckpt"

    # train_model(train_dataset, val_dataset, test_dataset, normalize, num_layers=num_layers, hidden_size=hidden_size, 
    #             logger_project_name="mi_hgnn_aug", batch_size=1024, regression=False, lr=0.0003, epochs=30, 
    #             seed=0, devices=1, early_stopping=True)
    
    # pred, labels = predict(checkpoint_path, train_dataset, "data/test_predictions_1.pt", "data/test_labels_1.pt")
    
    pred, labels, acc, f1_s0, f1_s1, f1_s2, f1_s3, f1_s4, f1_s5, endcaps_avg_f1 = evaluate_model(checkpoint_path, train_dataset)
    print(pred.shape)
    print(labels.shape)
    print(acc)
    print(endcaps_avg_f1)

    # check_model(checkpoint_path)"
    

if __name__ == "__main__":
    main()