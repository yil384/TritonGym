# Test fixture written for TritonGym in KernelBench's problem format (not KernelBench content).
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        return x.reshape(batch_size, -1).mean(dim=1)

batch_size = 2048
width = 2048

def get_inputs():
    return [torch.rand(batch_size, width)]

def get_init_inputs():
    return []
