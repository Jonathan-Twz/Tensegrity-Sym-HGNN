import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchmetrics
import torchmetrics.classification
from torch import optim
import pytorch_lightning as L
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
import numpy as np
from pathlib import Path
import names
import yaml

import torch.nn.functional as F

class CrossEntropyLossMetric:
    """Simplified Cross Entropy Loss Metric"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.losses = []
    
    def __call__(self, y_pred, y_true):
        loss = F.cross_entropy(y_pred, y_true)
        self.losses.append(loss.item())
        return loss
    
    def compute(self):
        return torch.tensor(sum(self.losses) / len(self.losses))

class BinaryF1Score:
    """Simplified Binary F1 Score Metric"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
    
    def __call__(self, y_pred, y_true):
        y_pred = y_pred.int()
        y_true = y_true.int()
        
        tp = ((y_pred == 1) & (y_true == 1)).sum().item()
        fp = ((y_pred == 1) & (y_true == 0)).sum().item()
        fn = ((y_pred == 0) & (y_true == 1)).sum().item()
        
        self.tp += tp
        self.fp += fp
        self.fn += fn
        
        return torch.tensor(0.0)  # Return placeholder
    
    def compute(self):
        if self.tp + self.fp == 0:
            precision = 0.0
        else:
            precision = self.tp / (self.tp + self.fp)
        
        if self.tp + self.fn == 0:
            recall = 0.0
        else:
            recall = self.tp / (self.tp + self.fn)
        
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        
        return torch.tensor(f1)

class TensegrityCNN(nn.Module):
    def __init__(self, input_channels=27, sequence_length=100, num_classes=64):
        super(TensegrityCNN, self).__init__()
        self.input_channels = input_channels
        self.sequence_length = sequence_length
        self.num_classes = num_classes
        
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=input_channels,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=64,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=64,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=128,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        # Calculate input feature size for fully connected layers
        # After two MaxPool1d, sequence length becomes sequence_length // 4
        conv_output_size = 128 * (sequence_length // 4)
        
        self.fc = nn.Sequential(
            nn.Linear(in_features=conv_output_size,
                      out_features=2048),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=2048,
                      out_features=512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=512,
                      out_features=num_classes),
        )

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_channels)
        x = x.permute(0, 2, 1)  # (batch_size, input_channels, sequence_length)
        block1_out = self.block1(x)
        block2_out = self.block2(block1_out)
        block2_out_reshape = block2_out.view(block2_out.shape[0], -1)
        fc_out = self.fc(block2_out_reshape)
        return fc_out


class TensegrityCNNDataset(Dataset):
    """
    CNN dataset class for loading tensegrity data and converting to CNN format
    Supports single file or multiple files, supports random selection of specified number of samples
    """
    def __init__(self, file_paths, history_length=100, normalize=False, filter_invalid_labels=True, 
                 num_samples_per_file=None, random_seed=42, use_augmentation=False, config_path="../models/tensegrity-symmetry-config.yaml"):
        """
        Args:
            file_paths: Data file path(s), can be string (single file) or list (multiple files)
            history_length: History length (sequence length)
            normalize: Whether to normalize data
            filter_invalid_labels: Whether to filter invalid labels (True for training, False for testing)
            num_samples_per_file: Number of samples per file, None means use all samples
            random_seed: Random seed

            use_augmentation: Whether to use symmetry data augmentation
            config_path: Path to symmetry configuration file
        """
        super().__init__()
        
        # Ensure file_paths is a list
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        
        # Store file paths
        self.file_paths = file_paths
        
        # Load valid labels
        valid_label_path = "../data/valid_labels.txt"
        self.valid_labels = set()
        if filter_invalid_labels and valid_label_path is not None:
            with open(valid_label_path, 'r') as f:
                for line in f:
                    label = tuple(int(x) for x in line.strip().split())
                    self.valid_labels.add(label)

        self.data = []
        invalid_count = 0
        total_samples = 0
        
        # Set random seed
        np.random.seed(random_seed)
        
        # Iterate over all files
        for file_path in file_paths:
            print(f"Loading data from: {file_path}")
            file_samples = 0
            file_invalid = 0
            file_data = []  # Temporarily store data for current file
            
            # Step 1: Load and filter data
            with open(file_path, 'r') as file:
                for line in file:
                    values = [float(x) for x in line.split()]
                    imu_data = values[1:19]  # 18 IMU features
                    tendon_length = values[19:28]  # 9 tendon lengths
                    label = tuple(int(round(x)) for x in values[34:])  # 6 contact labels
                    
                    if not filter_invalid_labels or valid_label_path is None or label in self.valid_labels:
                        file_data.append([imu_data, tendon_length, label])
                        file_samples += 1
                    else:
                        file_invalid += 1
                        invalid_count += 1
            
            print(f"  - Valid samples after filtering: {file_samples}, Invalid labels filtered: {file_invalid}")
            
            # Step 2: Randomly select from valid samples
            if num_samples_per_file is not None:
                if file_samples < num_samples_per_file:
                    print(f"  Warning: File {file_path} only has {file_samples} valid samples, fewer than requested {num_samples_per_file}")
                    print(f"  Using all {file_samples} valid samples")
                    selected_data = file_data
                else:
                    # Randomly select specified number of samples from valid samples
                    all_indices = list(range(file_samples))
                    selected_indices = np.random.choice(all_indices, num_samples_per_file, replace=False)
                    selected_data = [file_data[i] for i in selected_indices]
                    print(f"  - Randomly selected {num_samples_per_file} samples from {file_samples} valid samples")
            else:
                selected_data = file_data
                print(f"  - Using all {file_samples} valid samples")
            
            # Add to total data
            self.data.extend(selected_data)
            total_samples += len(selected_data)
            print(f"  - Finally loaded {len(selected_data)} samples")
        
        if filter_invalid_labels:
            print(f"Total: {total_samples} samples loaded, {invalid_count} invalid labels filtered.")
        else:
            print(f"Total: {total_samples} samples loaded (no label filtering).")
        
        self.history_length = history_length
        self.length = len(self.data) - self.history_length + 1
        self.normalize = normalize
        
        # Symmetry augmentation support
        self.use_augmentation = use_augmentation
        with open(config_path, 'r') as f:
            self.sym_config = yaml.safe_load(f)
        
        # If using data augmentation, create datasets for all 6 symmetry operations
        if use_augmentation:
            self._create_augmented_dataset(num_samples_per_file)
        else:
            # Single dataset, set default symmetry
            self.symmetry_op = "identity"

    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        # Get sequence data
        sequence_data = []
        for i in range(idx, idx + self.history_length):
            imu_data = self.data[i][0]  # 18 IMU features
            tendon_data = self.data[i][1]  # 9 tendon lengths
            # Combine into 27 features
            combined_features = imu_data + tendon_data
            sequence_data.append(combined_features)
        
        # Convert to numpy array
        sequence_array = np.array(sequence_data, dtype=np.float32)  # (history_length, 27)
        
        # Normalize
        if self.normalize:
            sequence_array = (sequence_array - np.mean(sequence_array, axis=0)) / (np.std(sequence_array, axis=0) + 1e-8)
        
        # Get label (use label of the last time step in sequence)
        label = np.array(self.data[idx + self.history_length - 1][2], dtype=np.float32)
        
        # Apply symmetry operation
        sequence_array, label = self._apply_symmetry(sequence_array, label)
        
        return torch.tensor(sequence_array), torch.tensor(label)
    
    def _apply_symmetry(self, sequence_array, label):
        """
        Apply symmetry operation to sequence data and label
        """
        # Separate IMU data and tendon data
        imu_data = sequence_array[:, :18]  # First 18 features are IMU data
        tendon_data = sequence_array[:, 18:]  # Last 9 features are tendon data
        
        # Apply IMU symmetry
        imu_data_aug = self._apply_imu_symmetry(imu_data)
        
        # Apply tendon symmetry
        tendon_data_aug = self._apply_tendon_symmetry(tendon_data)
        
        # Apply label symmetry
        label_aug = self._apply_label_symmetry(label)

        
        # Recombine data
        sequence_array_aug = np.concatenate([imu_data_aug, tendon_data_aug], axis=1)
        
        return sequence_array_aug, label_aug
    
    def _apply_imu_symmetry(self, imu_data):
        """
        Apply symmetry operation to IMU data
        """
        # IMU data shape: (history_length, 18)
        # 18 features = 3 IMUs * 6 features (3 linear accelerations + 3 angular velocities)
        
        # Get rod symmetry configuration
        perm = self.sym_config["permutation_Q_rod"].get(self.symmetry_op, None)
        coeff = self.sym_config["coeff_Q_rod"].get(self.symmetry_op, None)
        
        if perm is None or coeff is None:
            return imu_data
        
        # Rearrange data for 3 IMUs
        imu_aug = np.zeros_like(imu_data)
        for i in range(3):  # 3 IMUs
            source_idx = perm[i]  # Source IMU index
            target_idx = i  # Target IMU index
            
            # Copy linear acceleration (3 features)
            acc_start_src = source_idx * 6
            acc_end_src = acc_start_src + 3
            acc_start_tgt = target_idx * 6
            acc_end_tgt = acc_start_tgt + 3
            
            imu_aug[:, acc_start_tgt:acc_end_tgt] = imu_data[:, acc_start_src:acc_end_src]
            
            # Copy angular velocity (3 features)
            gyro_start_src = acc_end_src
            gyro_end_src = gyro_start_src + 3
            gyro_start_tgt = acc_end_tgt
            gyro_end_tgt = gyro_start_tgt + 3
            
            imu_aug[:, gyro_start_tgt:gyro_end_tgt] = imu_data[:, gyro_start_src:gyro_end_src]
        
        # Apply coefficient transformation
        for i in range(3):
            for j in range(6):  # 6 features
                feature_idx = i * 6 + j
                coeff_val = coeff[j]
                imu_aug[:, feature_idx] *= coeff_val
        
        # For flip operations, additional internal rearrangement is needed
        if self.symmetry_op in ["f", "fr", "fr2"]:
            internal_perm = [1, 0, 2, 4, 3, 5]  # Internal rearrangement
            for i in range(3):
                start_idx = i * 6
                end_idx = start_idx + 6
                imu_aug[:, start_idx:end_idx] = imu_aug[:, start_idx:end_idx][:, internal_perm]
        
        return imu_aug
    
    def _apply_tendon_symmetry(self, tendon_data):
        """
        Apply symmetry operation to tendon data
        """
        # Tendon data shape: (history_length, 9)
        # 9 features correspond to 9 tendons
        
        # Get tendon symmetry configuration
        perm = self.sym_config["permutation_Q_ts"].get(self.symmetry_op, None)
        coeff = self.sym_config["coeff_Q_ts"].get(self.symmetry_op, None)
        
        if perm is None or coeff is None:
            return tendon_data
        
        # Apply permutation and coefficients
        tendon_aug = np.zeros_like(tendon_data)
        for i in range(9):
            source_idx = perm[i]
            coeff_val = coeff[i]
            tendon_aug[:, i] = tendon_data[:, source_idx] * coeff_val
        
        return tendon_aug
    
    def _apply_label_symmetry(self, label):
        """
        Apply symmetry operation to labels
        """
        # Label shape: (6,)
        # 6 labels correspond to contact states of 6 endcaps
        
        # Get label symmetry configuration
        perm = self.sym_config["permutation_Q_ls"].get(self.symmetry_op, None)
        coeff = self.sym_config["coeff_Q_ls"].get(self.symmetry_op, None)
        
        if perm is None or coeff is None:
            return label
        
        # Apply permutation and coefficients
        label_aug = np.zeros_like(label)
        for i in range(6):
            source_idx = perm[i]
            coeff_val = coeff[i]
            label_aug[i] = label[source_idx] * coeff_val
        
        return label_aug
    
    def _create_single_dataset(self):
        """Create single dataset (no augmentation)"""
        # Dataset already created in __init__, no extra processing needed
        pass
    
    def _create_augmented_dataset(self, num_samples_per_file):
        """Create augmented dataset (all 6 symmetry operations)"""
        from torch.utils.data import ConcatDataset, Subset
        import numpy as np
        
        print("Using symmetry data augmentation...")
        symmetry_ops = ["identity", "r", "r2", "f", "fr", "fr2"]
        ds_list = []
        
        # Use already loaded data, no re-sampling
        # Use sequence length (considering boundary effects of history_length)
        total_samples = self.length
        print(f"  Using {len(self.data)} preloaded raw samples, creating {total_samples} sequences for data augmentation")
        
        # Create dataset instance for each symmetry operation
        for op in symmetry_ops:
            print(f"  Creating dataset for symmetry operation '{op}'...")
            # Create single dataset instance, set symmetry operation
            ds_aug = self._create_single_symmetry_dataset(op)
            
            # Use all samples (no secondary sampling)
            ds_subset = Subset(ds_aug, np.arange(total_samples))
            ds_list.append(ds_subset)
            print(f"    Added {len(ds_subset)} samples")
        
        # Concatenate all datasets
        self.augmented_dataset = ConcatDataset(ds_list)
        print(f"Total dataset size: {len(self.augmented_dataset)}")
    
    def _create_single_symmetry_dataset(self, symmetry_op):
        """Create dataset for a single symmetry operation"""
        # Create a new dataset instance, copying all attributes of current instance
        ds = TensegrityCNNDataset.__new__(TensegrityCNNDataset)
        ds.file_paths = self.file_paths
        ds.history_length = self.history_length
        ds.normalize = self.normalize
        ds.filter_invalid_labels = True
        ds.num_samples_per_file = None
        ds.random_seed = 42
        ds.use_augmentation = False
        ds.symmetry_op = symmetry_op
        ds.sym_config = self.sym_config
        ds.data = self.data
        ds.length = self.length
        
        # Initialize parent class
        super(TensegrityCNNDataset, ds).__init__()
        
        return ds
    
    def __len__(self):
        if self.use_augmentation:
            return len(self.augmented_dataset)
        else:
            return self.length
    
    def __getitem__(self, idx):
        if self.use_augmentation:
            return self.augmented_dataset[idx]
        else:
            return self._get_single_item(idx)
    
    def _get_single_item(self, idx):
        """Get single data item (no augmentation)"""
        # Get sequence data
        sequence_data = []
        for i in range(idx, idx + self.history_length):
            imu_data = self.data[i][0]  # 18 IMU features
            tendon_data = self.data[i][1]  # 9 tendon lengths
            # Combine into 27 features
            combined_features = imu_data + tendon_data
            sequence_data.append(combined_features)
        
        # Convert to numpy array
        sequence_array = np.array(sequence_data, dtype=np.float32)  # (history_length, 27)
        
        # Normalize
        if self.normalize:
            sequence_array = (sequence_array - np.mean(sequence_array, axis=0)) / (np.std(sequence_array, axis=0) + 1e-8)
        
        # Get label (use label of the last time step in sequence)
        label = np.array(self.data[idx + self.history_length - 1][2], dtype=np.float32)
        
        # Apply symmetry operation
        sequence_array, label = self._apply_symmetry(sequence_array, label)
        
        return torch.tensor(sequence_array), torch.tensor(label)


class Base_Lightning(L.LightningModule):
    """
    Defines training, validation, testing, and prediction steps, as well as the optimizer
    """
    def __init__(self, optimizer: str, lr: float):
        super().__init__()
        self.optimizer = optimizer
        self.lr = lr

        # Set metrics
        self.metric_ce = CrossEntropyLossMetric()
        self.metric_acc = torchmetrics.Accuracy(task="multiclass", num_classes=64)
        self.metric_f1_s0 = BinaryF1Score()
        self.metric_f1_s1 = BinaryF1Score()
        self.metric_f1_s2 = BinaryF1Score()
        self.metric_f1_s3 = BinaryF1Score()
        self.metric_f1_s4 = BinaryF1Score()
        self.metric_f1_s5 = BinaryF1Score()

        # Set loss variables
        self.ce_loss = None
        self.acc = None
        self.f1_s0 = None
        self.f1_s1 = None
        self.f1_s2 = None
        self.f1_s3 = None
        self.f1_s4 = None
        self.f1_s5 = None

    def log_losses(self, step_name: str, on_step: bool):
        on_epoch = not on_step
        
        self.log(step_name + "_CE_loss", self.ce_loss, on_step=on_step, on_epoch=on_epoch)
        self.log(step_name + "_Accuracy", self.acc, on_step=on_step, on_epoch=on_epoch)
        self.log(step_name + "_F1_Score_Endcap_Avg",
                (self.f1_s0 + self.f1_s1 + self.f1_s2 + self.f1_s3 + self.f1_s4 + self.f1_s5) / 6.0,
                on_step=on_step, on_epoch=on_epoch)
        self.log(step_name + "_F1_Score_S0", self.f1_s0, on_step=on_step, on_epoch=on_epoch)
        self.log(step_name + "_F1_Score_S1", self.f1_s1, on_step=on_step, on_epoch=on_epoch)
        self.log(step_name + "_F1_Score_S2", self.f1_s2, on_step=on_step, on_epoch=on_epoch)
        self.log(step_name + "_F1_Score_S3", self.f1_s3, on_step=on_step, on_epoch=on_epoch)
        self.log(step_name + "_F1_Score_S4", self.f1_s4, on_step=on_step, on_epoch=on_epoch)
        self.log(step_name + "_F1_Score_S5", self.f1_s5, on_step=on_step, on_epoch=on_epoch)

    def calculate_losses_step(self, y: torch.Tensor, y_pred: torch.Tensor, is_validation=False):
        batch_size = y_pred.shape[0]
        
        # Ensure all tensors are on the same device
        device = y_pred.device
        y = y.to(device)
        
        # Calculate 64-class accuracy
        y_64 = self.classification_conversion_64_class_labels(y)
        y_64 = y_64.to(device)
        self.acc = self.metric_acc(torch.argmax(y_pred, dim=1), y_64)
        
        # Calculate cross-entropy loss
        self.ce_loss = self.metric_ce(y_pred, y_64)
        
        # Calculate F1 score for each endcap
        y_pred_binary = self.classification_conversion_64_class_to_binary(y_pred)
        y_pred_binary = y_pred_binary.to(device)
        y = y.to(device)
        
        self.f1_s0 = self.metric_f1_s0(y_pred_binary[:,0], y[:,0])
        self.f1_s1 = self.metric_f1_s1(y_pred_binary[:,1], y[:,1])
        self.f1_s2 = self.metric_f1_s2(y_pred_binary[:,2], y[:,2])
        self.f1_s3 = self.metric_f1_s3(y_pred_binary[:,3], y[:,3])
        self.f1_s4 = self.metric_f1_s4(y_pred_binary[:,4], y[:,4])
        self.f1_s5 = self.metric_f1_s5(y_pred_binary[:,5], y[:,5])
        
        # if is_validation:
            # print(f"Endcap 1 Predict: {y_pred_binary[:,0]}, Endcap 1 Actual: {y[:,0]}")
            # print(f"Endcap 2 Predict: {y_pred_binary[:,1]}, Endcap 2 Actual: {y[:,1]}")
            # print(f"Endcap 3 Predict: {y_pred_binary[:,2]}, Endcap 3 Actual: {y[:,2]}")
            # print(f"Endcap 4 Predict: {y_pred_binary[:,3]}, Endcap 4 Actual: {y[:,3]}")
            # print(f"Endcap 5 Predict: {y_pred_binary[:,4]}, Endcap 5 Actual: {y[:,4]}")
            # print(f"Endcap 6 Predict: {y_pred_binary[:,5]}, Endcap 6 Actual: {y[:,5]}")

    def calculate_losses_epoch(self):
        self.ce_loss = self.metric_ce.compute()
        self.acc = self.metric_acc.compute()
        self.f1_s0 = self.metric_f1_s0.compute()
        self.f1_s1 = self.metric_f1_s1.compute()
        self.f1_s2 = self.metric_f1_s2.compute()
        self.f1_s3 = self.metric_f1_s3.compute()
        self.f1_s4 = self.metric_f1_s4.compute()
        self.f1_s5 = self.metric_f1_s5.compute()

    def reset_all_metrics(self):
        self.metric_ce.reset()
        self.metric_acc.reset()
        self.metric_f1_s0.reset()
        self.metric_f1_s1.reset()
        self.metric_f1_s2.reset()
        self.metric_f1_s3.reset()
        self.metric_f1_s4.reset()
        self.metric_f1_s5.reset()

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        self.calculate_losses_step(y, y_pred)
        self.log_losses("train", on_step=True)
        return self.ce_loss

    def on_validation_epoch_start(self):
        self.reset_all_metrics()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        self.calculate_losses_step(y, y_pred, True)
        return self.ce_loss

    def on_validation_epoch_end(self):
        self.calculate_losses_epoch()
        self.log_losses("val", on_step=False)

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        self.calculate_losses_step(y, y_pred)
        y_64 = self.classification_conversion_64_class_labels(y)
        return y_64, torch.argmax(y_pred, dim=1)

    def configure_optimizers(self):
        if self.optimizer == "adam":
            optimizer = optim.Adam(self.parameters(), lr=self.lr)
        elif self.optimizer == "sgd":
            optimizer = optim.SGD(self.parameters(), lr=self.lr)
        else:
            raise ValueError("Invalid optimizer setting")
        return optimizer

    def classification_conversion_64_class_labels(self, y: torch.Tensor):
        """Convert 6-bit binary labels to 64-class integer labels"""
        device = y.device
        y_np = y.cpu().numpy()
        y_new = np.zeros((y.shape[0], 1))
        for i in range(0, y.shape[0]):
            y_new[i] = y_np[i, 0] * 32 + y_np[i, 1] * 16 + y_np[i, 2] * 8 + y_np[i, 3] * 4 + y_np[i, 4] * 2 + y_np[i, 5]
        return torch.tensor(y_new, dtype=torch.int64, device=device).squeeze(dim=1)

    def classification_conversion_64_class_to_binary(self, y_pred: torch.Tensor):
        """Convert 64-class predictions to 6-bit binary predictions"""
        device = y_pred.device
        y_pred_binary = torch.zeros((y_pred.shape[0], 6), device=device)
        for i in range(6):
            y_pred_binary[:, i] = (torch.argmax(y_pred, dim=1) // (2**(5-i))) % 2
        return y_pred_binary


class TensegrityCNN_Lightning(Base_Lightning):
    def __init__(self, input_channels=27, sequence_length=100, num_classes=64, 
                 optimizer="adam", lr=0.003):
        super().__init__(optimizer, lr)
        self.model = TensegrityCNN(input_channels, sequence_length, num_classes)
        self.save_hyperparameters()

    def forward(self, x):
        return self.model(x)


class contact_cnn_1block(nn.Module):
    def __init__(self):
        super(contact_cnn_1block, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=54,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=64,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )


        self.fc = nn.Sequential(
            nn.Linear(in_features=4800,
                      out_features=2048),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=2048,
                      out_features=512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=512,
                      out_features=16),
        )

    def forward(self, x):
        x = x.permute(0,2,1)
        block1_out = self.block1(x)
        block1_out_reshape = block1_out.view(block1_out.shape[0], -1)
        fc_out = self.fc(block1_out_reshape)
        return fc_out



class contact_cnn_1conv_2blocks(nn.Module):
    def __init__(self):
        super(contact_cnn_1conv_2blocks, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=54,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=64,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )


        self.fc = nn.Sequential(
            nn.Linear(in_features=4736,
                      out_features=2048),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=2048,
                      out_features=512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=512,
                      out_features=16),
        )

    def forward(self, x):
        x = x.permute(0,2,1)
        block1_out = self.block1(x)
        block2_out = self.block2(block1_out)
        block2_out_reshape = block2_out.view(block2_out.shape[0], -1)
        fc_out = self.fc(block2_out_reshape)
        return fc_out


class contact_cnn_4blocks(nn.Module):
    def __init__(self):
        super(contact_cnn_4blocks, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=54,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=64,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=64,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=128,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.block3 = nn.Sequential(
            nn.Conv1d(in_channels=128,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=256,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=256,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.block4 = nn.Sequential(
            nn.Conv1d(in_channels=256,
                      out_channels=512,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=512,
                      out_channels=512,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=512,
                      out_channels=512,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.fc = nn.Sequential(
            nn.Linear(in_features=4608,
                      out_features=2048),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=2048,
                      out_features=512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=512,
                      out_features=16),
        )

    def forward(self, x):
        x = x.permute(0,2,1)
        block1_out = self.block1(x)
        block2_out = self.block2(block1_out)
        block3_out = self.block3(block2_out)
        block4_out = self.block4(block3_out)

        block4_out_reshape = block4_out.view(block4_out.shape[0], -1)
        fc_out = self.fc(block4_out_reshape)
        return fc_out

class contact_cnn_256(nn.Module):
    def __init__(self):
        super(contact_cnn_256, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=54,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=128,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=128,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=256,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.block3 = nn.Sequential(
            nn.Conv1d(in_channels=256,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=256,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=256,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.block4 = nn.Sequential(
            nn.Conv1d(in_channels=256,
                      out_channels=512,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=512,
                      out_channels=512,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv1d(in_channels=512,
                      out_channels=512,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2,
                         stride=2)
        )

        self.fc = nn.Sequential(
            nn.Linear(in_features=9472,
                      out_features=2048),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=2048,
                      out_features=512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=512,
                      out_features=16),
        )

    def forward(self, x):
        x = x.permute(0,2,1)
        block1_out = self.block1(x)
        block2_out = self.block2(block1_out)
        block2_out_reshape = block2_out.view(block2_out.shape[0], -1)
        fc_out = self.fc(block2_out_reshape)
        return fc_out


class contact_2d_cnn(nn.Module):
    def __init__(self):
        super(contact_2d_cnn, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=64,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=64,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv2d(in_channels=128,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=128,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv2d(in_channels=256,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv2d(in_channels=256,
                      out_channels=256,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2)
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(in_channels=256,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv2d(in_channels=128,
                      out_channels=128,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.Conv2d(in_channels=128,
                      out_channels=64,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.Dropout(p=0.5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2)
        )

        self.fc = nn.Sequential(
            nn.Linear(in_features=2304,
                      out_features=1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=1024,
                      out_features=512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=512,
                      out_features=16),
        )

    def forward(self, x):
        x = x.reshape(x.shape[0], 1, x.shape[1], x.shape[2])
        block1_out = self.block1(x)
        block2_out = self.block2(block1_out)
        block3_out = self.block3(block2_out)
        block4_out = self.block4(block3_out)
        block4_out_reshape = block4_out.view(block4_out.shape[0], -1)
        fc_out = self.fc(block4_out_reshape)
        return fc_out
