import torch
import os

def count_parameters(model):
    """
    Count number of learnable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_checkpoint(model, epoch, checkpoint_dir, stats):
    """
    Save a checkpoint file to 'checkpoint_dir'
    """
    state = {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "stats": stats,
    }
    filename = os.path.join(checkpoint_dir, "epoch={}.checkpoint.pth.tar".format(epoch))
    torch.save(state, filename)

def restore_checkpoint(model, checkpoint_dir, cuda=True, force=False, pretrain=False):
    """
    Restore model from checkpoint if it exists.
    Returns the model and the current epoch
    """
    try:
        cp_files = [
            file_
            for file_ in os.listdir(checkpoint_dir)
            if file_.startswith("epoch=") and file_.endswith(".checkpoint.pth.tar")
        ]
    except FileNotFoundError:
        cp_files = None
        os.makedirs(checkpoint_dir)

def train_epoch(loader, model, criterion, optimizer):
    running_loss = 0.0
    total_batches = len(loader)
    for imu_data, tendon_length, label, label_probs in loader:
        label_probs = label_probs.detach()
        optimizer.zero_grad()
        outputs = model(imu_data, tendon_length)
        loss = criterion(outputs, label_probs)
        loss.backward() ## find gradient
        optimizer.step() ## update parameters
        running_loss += loss.item()
    return running_loss / total_batches