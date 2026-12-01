# Test fixture written for TritonGym in KernelBench's problem format (not KernelBench content).
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, mask):
        return torch.softmax(x.masked_fill(~mask, -1e4), dim=-1)

rows = 32
cols = 64

def get_inputs():
    x = torch.rand(rows, cols)
    mask = torch.randint(0, 2, (rows, cols)).bool()
    return [x, mask]

def get_init_inputs():
    return []
