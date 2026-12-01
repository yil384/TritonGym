# Test fixture written for TritonGym in KernelBench's problem format (not KernelBench content).
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim: int):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.relu(x).sum(dim=self.dim) * scale

batch_size = 4096
input_shape = (3001,)
dim = 1
features = 7

def get_inputs():
    x = torch.randn(batch_size, *input_shape, features)
    scale = 0.5
    return [x, scale]

def get_init_inputs():
    return [dim]
