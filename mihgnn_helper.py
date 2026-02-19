import torch
import torchmetrics
import torchmetrics.classification
from torch import optim, nn
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from torch_geometric.profile import count_parameters

import pytorch_lightning as L
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

import numpy as np

from pathlib import Path
import names

from utils.metrics import CrossEntropyLossMetric, BinaryF1Score
from models.mihgnn import MIHGNN

class Base_Lightning(L.LightningModule):
    """
    Define training, validation, test, and prediction 
    steps used by all models, in addition to the 
    optimizer.
    """
    def __init__(self, optimizer: str, lr: float, regression: bool):
        """
        Parameters: 
            optimizer (str) - A string representing the optimizer to use. 
                Currently supports "adam" and "sgd".
            lr (float) - The learning rate of the optimizer.
            regression (bool) - If true, use regression losses. If false,
                use classification losses.
        """
        # ====== Setup input parameters ======
        super().__init__()
        self.optimizer = optimizer
        self.lr = lr
        self.regression = regression

        # ====== Setup the metrics ======
        self.metric_mse: torchmetrics.MeanSquaredError = torchmetrics.regression.MeanSquaredError(squared=True)
        self.metric_rmse: torchmetrics.MeanSquaredError = torchmetrics.regression.MeanSquaredError(squared=False)
        self.metric_l1: torchmetrics.MeanSquaredError = torchmetrics.regression.MeanAbsoluteError()

        self.metric_ce = CrossEntropyLossMetric()
        self.metric_acc = torchmetrics.Accuracy(task="multiclass", num_classes=64)
        self.metric_f1_s0 = BinaryF1Score()
        self.metric_f1_s1 = BinaryF1Score()
        self.metric_f1_s2 = BinaryF1Score()
        self.metric_f1_s3 = BinaryF1Score()
        self.metric_f1_s4 = BinaryF1Score()
        self.metric_f1_s5 = BinaryF1Score()

        # ====== Setup loss variables ======
        self.mse_loss = None
        self.rmse_loss = None
        self.l1_loss = None
        self.ce_loss = None
        self.acc = None
        self.f1_s0 = None
        self.f1_s1 = None
        self.f1_s2 = None
        self.f1_s3 = None
        self.f1_s4 = None
        self.f1_s5 = None

    # ======================= Logging =======================
    def log_losses(self, step_name: str, on_step: bool):
        # Ensure one is enabled and one is disabled
        on_epoch = not on_step

        # Log the losses
        if self.regression:
            self.log(step_name + "_MSE_loss",
                    self.mse_loss,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_RMSE_loss",
                    self.rmse_loss,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_L1_loss",
                    self.l1_loss,
                    on_step=on_step,
                    on_epoch=on_epoch)
        else:
            self.log(step_name + "_CE_loss",
                    self.ce_loss,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_Accuracy",
                    self.acc,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_F1_Score_Endcap_Avg",
                    (self.f1_s0 + self.f1_s1 + self.f1_s2 + self.f1_s3 + self.f1_s4 + self.f1_s5) / 6.0,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_F1_Score_S0",
                    self.f1_s0,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_F1_Score_S1",
                    self.f1_s1,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_F1_Score_S2",
                    self.f1_s2,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_F1_Score_S3",
                    self.f1_s3,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_F1_Score_S4",
                    self.f1_s4,
                    on_step=on_step,
                    on_epoch=on_epoch)
            self.log(step_name + "_F1_Score_S5",
                    self.f1_s5,
                    on_step=on_step,
                    on_epoch=on_epoch)
            
    # ======================= Loss Calculation =======================
    def calculate_losses_step(self, y: torch.Tensor, y_pred: torch.Tensor, is_validation=False):
        if self.regression:
            y = y.flatten()
            y_pred = y_pred.flatten()
            self.mse_loss = self.metric_mse(y_pred, y)
            self.rmse_loss = self.metric_rmse(y_pred, y)
            self.l1_loss = self.metric_l1(y_pred, y)
        else:
            batch_size = y_pred.shape[0]
            # Calculate useful values
            y_pred_per_endcap, y_pred_per_endcap_prob, y_pred_per_endcap_prob_only_1 = \
                self.classification_calculate_useful_values(y_pred, batch_size)
            # Calculate CE_loss
            self.ce_loss = self.metric_ce(y_pred_per_endcap, y.long().flatten())
            # Calculate 64 class accuracy
            y_pred_64, y_64 = self.classification_conversion_64_class(y_pred_per_endcap_prob_only_1, y)
            y_64 = y_64.squeeze(dim=1)
            self.acc = self.metric_acc(torch.argmax(y_pred_64, dim=1), y_64)
            # Calculate binary class predictions for f1-scores
            y_pred_2 = torch.reshape(torch.argmax(y_pred_per_endcap_prob, dim=1), (batch_size, 6))
            self.f1_s0 = self.metric_f1_s0(y_pred_2[:,0], y[:,0])
            self.f1_s1 = self.metric_f1_s1(y_pred_2[:,1], y[:,1])
            self.f1_s2 = self.metric_f1_s2(y_pred_2[:,2], y[:,2])
            self.f1_s3 = self.metric_f1_s3(y_pred_2[:,3], y[:,3])
            self.f1_s4 = self.metric_f1_s4(y_pred_2[:,4], y[:,4])
            self.f1_s5 = self.metric_f1_s5(y_pred_2[:,5], y[:,5])
        # if is_validation:
        #     print(f"Endcap 1 Predict: {y_pred_2[:,0]}, Endcap 1 Actual: {y[:,0]}")
        #     print(f"Endcap 2 Predict: {y_pred_2[:,1]}, Endcap 2 Actual: {y[:,1]}")
        #     print(f"Endcap 3 Predict: {y_pred_2[:,2]}, Endcap 3 Actual: {y[:,2]}")
        #     print(f"Endcap 4 Predict: {y_pred_2[:,3]}, Endcap 4 Actual: {y[:,3]}")
        #     print(f"Endcap 5 Predict: {y_pred_2[:,4]}, Endcap 5 Actual: {y[:,4]}")
        #     print(f"Endcap 6 Predict: {y_pred_2[:,5]}, Endcap 6 Actual: {y[:,5]}")

    def calculate_losses_epoch(self) -> None:
        if self.regression:
            self.mse_loss = self.metric_mse.compute()
            self.rmse_loss = self.metric_rmse.compute()
            self.l1_loss = self.metric_l1.compute()
        else:
            self.ce_loss = self.metric_ce.compute()
            self.acc = self.metric_acc.compute()
            self.f1_s0 = self.metric_f1_s0.compute()
            self.f1_s1 = self.metric_f1_s1.compute()
            self.f1_s2 = self.metric_f1_s2.compute()
            self.f1_s3 = self.metric_f1_s3.compute()
            self.f1_s4 = self.metric_f1_s4.compute()
            self.f1_s5 = self.metric_f1_s5.compute()

    def reset_all_metrics(self) -> None:
        self.metric_mse.reset()
        self.metric_rmse.reset()
        self.metric_l1.reset()
        self.metric_ce.reset()
        self.metric_acc.reset()
        self.metric_f1_s0.reset()
        self.metric_f1_s1.reset()
        self.metric_f1_s2.reset()
        self.metric_f1_s3.reset()
        self.metric_f1_s4.reset()
        self.metric_f1_s5.reset()

    # ======================= Training =======================
    def training_step(self, batch, batch_idx):
        y, y_pred = self.step_helper_function(batch)
        self.calculate_losses_step(y, y_pred)
        self.log_losses("train", on_step=True)
        if self.regression:
            return self.mse_loss
        else:
            return self.ce_loss
        
    # ======================= Validation =======================
    def on_validation_epoch_start(self):
        self.reset_all_metrics()

    def validation_step(self, batch, batch_idx):
        y, y_pred = self.step_helper_function(batch)
        self.calculate_losses_step(y, y_pred, True)
        if self.regression:
            return self.mse_loss
        else:
            return self.ce_loss
        
    def on_validation_epoch_end(self):
        self.calculate_losses_epoch()
        self.log_losses("val", on_step=False)

    # ======================= Prediction =======================
    # Don't use these
    def on_predict_start(self):
        self.reset_all_metrics()

    def test_step(self, batch, batch_idx):
        """
        Returns the predicted values from the model given a specific batch.

        Returns:
            y (torch.Tensor) - Ground Truth labels per foot (GRF labels for
              regression, 16 class contact labels for classifiction)
            y_pred (torch.Tensor) - Predicted outputs (GRF labels per foot 
                for regression, 16 class predictions for classifications)
        """
        y, y_pred = self.step_helper_function(batch)
        self.calculate_losses_step(y, y_pred)

        if self.regression:
            return y, y_pred # GRFs
        else:
            y_pred_per_endcap, y_pred_per_endcap_prob, y_pred_per_endcap_prob_only_1 = \
                    self.classification_calculate_useful_values(y_pred, y_pred.shape[0])
            y_pred_64, y_64 = self.classification_conversion_64_class(y_pred_per_endcap_prob_only_1, y)
            y_64 = y_64.squeeze(dim=1)
            return y_64, torch.argmax(y_pred_64, dim=1) # 64 class
        
    def on_predict_end(self):
        self.calculate_losses_epoch()

    # ======================= Optimizer =======================
    def configure_optimizers(self):
        if self.optimizer == "adam":
            optimizer = optim.Adam(self.parameters(), lr=self.lr)
        elif self.optimizer == "sgd":
            optimizer = optim.SGD(self.parameters(), lr=self.lr)
        else:
            raise ValueError("Invalid optimizer setting")
        return optimizer
            
    # ======================= Helper Functions =======================
    def step_helper_function(self, batch):
        """
        Function that actually runs the model on the batch
        to get loss and model output.

        Returns:
            y: The ground truth labels with the shape (batch_size, 4).
            y_pred: The predicted model output. If self.regression, these are 
                just GRF values with the shape (batch_size, 4). If not 
                self.regression, then these are contact probabilty logits,
                two per foot, with shape (batch_size, 4). Foot order matches
                order of URDF file, and logit assumes first value is logit of
                no contact, and second value is logit of contact.

        """
        raise NotImplementedError
    
    def classification_calculate_useful_values(self, y_pred, batch_size):
        """
        Helper method that calculates useful values for us:

        Returns:
            y_pred_per_endcap (torch.Tensor): Contains contact probability logits per endcap, 
                in the shape (batch_size * 6, 2). In dimension 1, first value represents
                logit for no/unstable contact, and second value respresents logit for
                stable contact.
            y_pred_per_endcap_prob (torch.Tensor): Same as above, but contains probablity 
                values instead of logits.
            y_pred_per_endcap_prob_only_1 (torch.Tensor): Contains probabilities of stable
                contact for each foot, in the shape (batch_size, 6). Note that there are no
                probabilities of unstable contact.
        """
        y_pred_per_endcap = torch.reshape(y_pred, (batch_size * 6, 2))
        y_pred_per_endcap_prob = torch.nn.functional.softmax(y_pred_per_endcap, dim=1)
        y_pred_per_endcap_prob_only_1 = torch.reshape(y_pred_per_endcap_prob[:,1], (batch_size, 6))
        return y_pred_per_endcap, y_pred_per_endcap_prob, y_pred_per_endcap_prob_only_1
    
    def classification_conversion_64_class(self, y_pred_per_foot_prob_only_1: torch.Tensor, y: torch.Tensor):
        """
        Convert the y labels from individual endcap contact classes into a single 
        class out of 16 options. In other words, convert y from (batch_size, 4) to
        (batch_size, 1).

        Also, convert the y_pred_per_endcap_prob_only_1 from individual endcap contact 
        probabilities into a 64 class probability which comprises the six states. 
        In other words, convert y_pred from (batch_size, 6) to (batch_size, 64).

        Parameters:
            y_pred_per_endcap_prob_only_1(torch.Tensor): A Tensor of shape 
                (batch_size, 6), containing the probability values of stable contact 
                for each individual foot.
            y (torch.Tensor): A Tensor of shape (batch_size, 6).
        """
        # Convert y labels from four sets of 2 classes to one set of 64 classes
        # Represented by 6-digit binary numbers
        y_np = y.cpu().numpy()
        y_new = np.zeros((y.shape[0], 1))
        for i in range(0, y.shape[0]):
            y_new[i] = y_np[i, 0] * 32 + y_np[i, 1] * 16 + y_np[i, 2] * 8 + y_np[i, 3] * 4 + y_np[i, 4] * 2 + y_np[i, 5]
        y_new = torch.tensor(y_new, dtype=torch.int64)

        # Convert y_pred from two classes predictions per foot to a single 64 class prediction
        y_pred = y_pred_per_foot_prob_only_1
        y_pred_new = torch.zeros((y_pred.shape[0], 64))
        # Compute complement of foot contact probabilities once (1 - y_pred)
        y_pred_complement = 1 - y_pred
        for j in range(0, 64):
            # Determine foot probabilities based on the binary representation of j
            foot_0_prob = y_pred[:,0] if (np.floor(j / 32.0) % 2) else y_pred_complement[:,0]
            foot_1_prob = y_pred[:,1] if (np.floor(j / 16.0) % 2) else y_pred_complement[:,1]
            foot_2_prob = y_pred[:,2] if (np.floor(j / 8.0) % 2) else y_pred_complement[:,2]
            foot_3_prob = y_pred[:,3] if (np.floor(j / 4.0) % 2) else y_pred_complement[:,3]
            foot_4_prob = y_pred[:,4] if (np.floor(j / 2.0) % 2) else y_pred_complement[:,4]
            foot_5_prob = y_pred[:,5] if (j % 2) else y_pred_complement[:,5]
            # Combine the probabilities for the current class
            y_pred_new[:, j] = torch.mul(
                torch.mul(
                    torch.mul(foot_0_prob, foot_1_prob),
                    torch.mul(foot_2_prob, foot_3_prob)
                ), 
                torch.mul(foot_4_prob, foot_5_prob)
            )
        return y_pred_new, y_new
    
class Heterogeneous_GNN_Lightning(Base_Lightning):
    def __init__(self, hidden_channels: int, num_layers: int, data_metadata, dummy_batch, 
                 optimizer: str = "adam", lr: float = 0.003, regression: bool = False, 
                 activation_fn = nn.ReLU()):
        """
        Constructor for Heterogeneous GNN.

        Parameters:
            dummy_batch: Used to initialize the lazy modules.
            optimizer (str): String name of the optimizer that should
                be used.
            lr (float): The learning rate used by the model.

            See mihgnn.py for information on remaining parameters.
        """
        super().__init__(optimizer, lr, regression)
        self.model = MIHGNN(hidden_channels=hidden_channels,
                          num_layers=num_layers,
                          data_metadata=data_metadata,
                          regression=regression,
                          activation=activation_fn)
        self.regression = regression

        # Initialize lazy modules
        with torch.no_grad():
            self.model(x_dict=dummy_batch.x_dict,
                       edge_index_dict=dummy_batch.edge_index_dict)
        self.save_hyperparameters()

    def step_helper_function(self, batch):
        # Get the raw endcap output
        out_raw = self.model(x_dict=batch.x_dict,
                             edge_index_dict=batch.edge_index_dict)
        
        # Get the outputs from the endcap nodes
        batch_size = None
        if hasattr(batch, "batch_size"):
            batch_size = batch.batch_size
        else:
            batch_size = 1
        y_pred = torch.reshape(out_raw.squeeze(), (batch_size, self.model.out_channels_per_foot * 6))

        # Get the labels
        y = torch.reshape(batch.y, (batch_size, 6))
        return y, y_pred

def check_model(path_to_checkpoint: str):
    # Set the dtype to be 64 by default
    torch.set_default_dtype(torch.float64)
    checkpoint = torch.load(path_to_checkpoint)
    model = Heterogeneous_GNN_Lightning.load_from_checkpoint(path_to_checkpoint)
    # Load the state_dict into the model
    model.load_state_dict(checkpoint['state_dict'])

    # Now you can inspect the parameters using the model
    for name, param in model.named_parameters():
        print(f"Parameter name: {name}")
        print(f"Parameter shape: {param.shape}")
        print(f"Parameter values: {param.data}\n")   

def predict(path_to_checkpoint: str, predict_dataset: Subset, pred_save_path, label_save_path):
    # Set the dtype to be 64 by default
    torch.set_default_dtype(torch.float64)
    # Initialize the model
    model = Heterogeneous_GNN_Lightning.load_from_checkpoint(path_to_checkpoint)
    model.eval()
    model.freeze()

    device = "cpu"
    model = model.to(device)  # Move model to the appropriate device

    testLoader: DataLoader = DataLoader(predict_dataset, batch_size=100, shuffle=False)

    # Predict with the model
    pred = torch.zeros((0))
    labels = torch.zeros((0))

    with torch.no_grad():
        # Print visual output of prediction step
        total_batches = len(testLoader)
        batch_num = 0
        print("Prediction: ", batch_num, "/", total_batches, "\r", end="")
        for batch in testLoader:
            labels_batch, y_pred = model.step_helper_function(batch)
            model.calculate_losses_step(labels_batch, y_pred)

            # If classification, convert to 16 class predictions and labels
            if not model.model.regression:
                y_pred_per_endcap, y_pred_per_endcap_prob, y_pred_per_endcap_prob_only_1 = \
                    model.classification_calculate_useful_values(y_pred, y_pred.shape[0])
                pred_batch = y_pred_per_endcap_prob_only_1
            else:
                pred_batch = y_pred
            
            pred_batch = (pred_batch > 0.5).float()
            # print(f"Pred: {pred_batch}")
            # print(f"Label: {labels_batch}")
            # Append to the previously collected data
            pred = torch.cat((pred, pred_batch), dim=0)
            labels = torch.cat((labels, labels_batch), dim=0)

            # Print current status
            batch_num += 1
            print("Prediction: ", batch_num, "/", total_batches, "\r", end="")

        model.calculate_losses_epoch()
    
    torch.save(pred, pred_save_path)
    torch.save(labels, label_save_path)
    if not model.regression:
        return pred, labels
    else:
        raise NotImplementedError

    
def evaluate_model(path_to_checkpoint: str, predict_dataset: Subset):
    """
    Runs the provided model on the corresponding dataset,
    and returns the predicted values and the ground truth values.

    Returns:
        pred - Predicted values
        labels - Ground Truth values
        * - Additional arguments that correspond to the metrics tracked
            during the evaluation.
    """
    # Set the dtype to be 64 by default
    torch.set_default_dtype(torch.float64)

    # Initialize the model
    model = Heterogeneous_GNN_Lightning.load_from_checkpoint(path_to_checkpoint)
    model.eval()
    model.freeze()
    
    # Reset all metrics to ensure no previous state accumulation
    model.reset_all_metrics()

    # Determine the device (GPU if available, otherwise CPU)
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = "cpu"
    model = model.to(device)  # Move model to the appropriate device

    # Create a validation dataloader
    valLoader: DataLoader = DataLoader(predict_dataset, batch_size=512, shuffle=False, num_workers=15)

    # Predict with the model
    pred = torch.zeros((0))
    labels = torch.zeros((0))
    
    with torch.no_grad():
        # Print visual output of prediction step
        total_batches = len(valLoader)
        batch_num = 0
        print("Prediction: ", batch_num, "/", total_batches, "\r", end="")

        # Predict with the model
        for batch in valLoader:
            labels_batch, y_pred = model.step_helper_function(batch)
            model.calculate_losses_step(labels_batch, y_pred)

            # If classification, convert to 16 class predictions and labels
            if not model.model.regression:
                y_pred_per_endcap, y_pred_per_endcap_prob, y_pred_per_endcap_prob_only_1 = \
                    model.classification_calculate_useful_values(y_pred, y_pred.shape[0])
                y_pred_64, y_64 = model.classification_conversion_64_class(y_pred_per_endcap_prob_only_1, labels_batch)
                y_64 = y_64.squeeze(dim=1)
                pred_batch = torch.argmax(y_pred_64, dim=1)
                labels_batch = y_64
            else:
                pred_batch = y_pred
            
            # Append to the previously collected data
            pred = torch.cat((pred, pred_batch), dim=0)
            labels = torch.cat((labels, labels_batch), dim=0)

            # Print current status
            batch_num += 1
            print("Prediction: ", batch_num, "/", total_batches, "\r", end="")

        model.calculate_losses_epoch()
    
    if not model.regression:
        endcaps_avg_f1 = (model.f1_s0 + model.f1_s1 + model.f1_s2 + model.f1_s3 + model.f1_s4 + model.f1_s5) / 6.0
        return pred, labels, model.acc, model.f1_s0, model.f1_s1, model.f1_s2, model.f1_s3, model.f1_s4, model.f1_s5, endcaps_avg_f1
    else:
        raise NotImplementedError

def get_base_dataset(ds):
    if hasattr(ds, "get_data_metadata"):
        return ds
    elif hasattr(ds, "dataset"):
        return get_base_dataset(ds.dataset)
    elif hasattr(ds, "datasets"):
        # Return the first dataset in the concatenation.
        return get_base_dataset(ds.datasets[0])
    else:
        raise ValueError("Cannot extract base dataset with get_data_metadata")

def train_model(
        train_dataset: Subset,
        val_dataset: Subset,
        test_dataset: Subset,
        normalize: bool,  # Note, this is just so that we can log if the datasets were normalized.
        testing_mode: bool = False,
        disable_logger: bool = False,
        logger_project_name: str = None,
        batch_size: int = 100,
        num_layers: int = 8,
        optimizer: str = "adam",
        lr: float = 0.003,
        epochs: int = 30,
        hidden_size: int = 10,
        regression: bool = False,
        seed: int = 0,
        devices: int = 1,
        early_stopping: bool = False,
        checkpoint_path: str = None):
    """
    Train a learning model with the input datasets. If 
    'testing_mode' is enabled, limit the batches and epoch size
    so that the training completes quickly.

    Returns:
        path_to_save (str) - The path to the checkpoint folder
    """
    base_dataset = get_base_dataset(train_dataset)
    data_metadata = base_dataset.get_data_metadata()

    # Set appropriate settings for testing mode
    limit_train_batches = None
    limit_val_batches = None
    limit_test_batches = None
    limit_predict_batches = None
    num_workers = 10  # Changed to 0, disable multiprocessing to avoid data caching issues
    persistent_workers = False  # Disable persistent_workers
    if testing_mode:
        limit_train_batches = 10
        limit_val_batches = 5
        limit_test_batches = 5
        limit_predict_batches = limit_test_batches * batch_size
        num_workers = 1
        persistent_workers = False
    
    # Clean GPU cache and garbage collection
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # ending wandb run (if exsits)
    import wandb
    if wandb.run is not None:
        wandb.finish()
    
    # Set the dtype to be 64 by default
    torch.set_default_dtype(torch.float64)

    # Create the dataloaders
    trainLoader: DataLoader = DataLoader(train_dataset,
                                         batch_size=batch_size,
                                         shuffle=True,
                                         num_workers=num_workers,
                                         persistent_workers=persistent_workers)
    valLoader: DataLoader = DataLoader(val_dataset,
                                       batch_size=batch_size,
                                       shuffle=False,
                                       num_workers=num_workers,
                                       persistent_workers=persistent_workers)
    testLoader: DataLoader = DataLoader(test_dataset,
                                        batch_size=batch_size,
                                        shuffle=False,
                                        num_workers=num_workers)
    
    # Set a random seed (need to be before we get dummy_batch)
    seed_everything(seed, workers=True)

    # Get a dummy_batch directly from the base dataset (not through DataLoader)
    # This avoids any iterator state issues
    from torch_geometric.loader import DataLoader as PyGDataLoader
    temp_loader = PyGDataLoader([base_dataset[0]], batch_size=1, shuffle=False)
    dummy_batch = next(iter(temp_loader))
    del temp_loader
    
    lightning_model = Heterogeneous_GNN_Lightning(
        hidden_channels=hidden_size,
        num_layers=num_layers,
        data_metadata=data_metadata,
        dummy_batch=dummy_batch,
        optimizer=optimizer,
        lr=lr,
        regression=regression)
    model_parameters = count_parameters(lightning_model.model)

    # Create Logger
    wandb_logger = False
    path_to_save = None
    if not disable_logger:
        if logger_project_name is None:
            raise ValueError(
                "Need to define \"logger_project_name\" if logger is enabled.")
        wandb_logger = WandbLogger(project=logger_project_name)
        wandb_logger.watch(lightning_model, log="all")
        wandb_logger.experiment.config["batch_size"] = batch_size
        wandb_logger.experiment.config["normalize"] = normalize
        wandb_logger.experiment.config["num_parameters"] = model_parameters
        wandb_logger.experiment.config["seed"] = seed
        path_to_save = str(Path("checkpoints", wandb_logger.experiment.name))
    else:
        path_to_save = str(
            Path("checkpoints", "heterogeneous_gnn_" + names.get_full_name()))
    
    # Set up precise checkpointing
    monitor = "val_CE_loss"
    checkpoint_callback = ModelCheckpoint(dirpath=path_to_save,
                                          filename='{epoch}-{' + monitor +
                                          ':.5f}',
                                          save_top_k=5,
                                          mode='min',
                                          monitor=monitor)
    last_model_callback = ModelCheckpoint(dirpath=path_to_save,
                                          filename='{epoch}-{' + monitor +
                                          ':.5f}',
                                          save_top_k=1,
                                          mode='max',
                                          monitor="epoch")
    
    # Lower precision of operations for faster training
    torch.set_float32_matmul_precision("medium")

    # Setup early stopping mechanism to match MorphoSymm-Replication
    callbacks = [checkpoint_callback, last_model_callback]
    if early_stopping:
        callbacks.append(EarlyStopping(monitor=monitor, patience=10, mode='min'))

    

    # Train the model and test
    trainer = L.Trainer(
        default_root_dir=path_to_save,
        deterministic=True,  # Reproducability
        devices=devices,
        accelerator="auto",
        # profiler="simple",
        max_epochs=epochs,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        limit_test_batches=limit_test_batches,
        limit_predict_batches=limit_predict_batches,
        check_val_every_n_epoch=1,
        enable_progress_bar=True,
        logger=wandb_logger,
        callbacks=callbacks)
    # Load from checkpoint if provided
    if checkpoint_path is not None:
        lightning_model = Heterogeneous_GNN_Lightning.load_from_checkpoint(checkpoint_path)
        trainer.fit(lightning_model, trainLoader, valLoader, ckpt_path=checkpoint_path)
    else:
        trainer.fit(lightning_model, trainLoader, valLoader)
    trainer.test(lightning_model, dataloaders=testLoader, verbose=True)

    # Return best checkpoint file path
    best_ckpt_path = checkpoint_callback.best_model_path
    if best_ckpt_path:
        return best_ckpt_path
    else:
        # if not best ckpt file path return the last ckpt path
        return last_model_callback.best_model_path or path_to_save
