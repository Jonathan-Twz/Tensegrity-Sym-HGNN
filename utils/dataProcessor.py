import torch
import torch.nn as nn

class TemporalConvNet(nn.Module):
    def __init__(self, input_size, output_size, kernel_size=3):
        super(TemporalConvNet, self).__init__()
        # Define a 1D convolutional layer
        self.temporal_conv = nn.Conv1d(in_channels=input_size, out_channels=output_size, kernel_size=kernel_size, padding=kernel_size//2)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # Input shape: (batch size, input size, sequence length)
        x = self.temporal_conv(x)
        x = self.softmax(x)
        x = x[:, :, -1]
        return x
    

class SelectLastStep(nn.Module):
    def __init__(self):
        super(SelectLastStep, self).__init__()

    def forward(self, x):
        # x shape: (batch_size, num_features, seq_length)
        x = x[:, :, -1]  # Select the last time step
        return x