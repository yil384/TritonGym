# Test fixture written for TritonGym in KernelBench's problem format (not KernelBench content).
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return torch.matmul(A, B)

M = 1024 * 2
K = 999
N = 64

def get_inputs():
    A = torch.rand(M, K)
    B = torch.randn(K, N)
    return [A, B]

def get_init_inputs():
    return []
