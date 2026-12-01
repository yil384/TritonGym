import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Performs batched matrix multiplication (C = A * B) where A, B, and C have the same batch dimension.
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs batched matrix multiplication.

        Args:
            A: Input tensor of shape (batch_size, m, k).
            B: Input tensor of shape (batch_size, k, n).

        Returns:
            C: Output tensor of shape (batch_size, m, n).
        """
        return torch.bmm(A, B)

batch_size = 128
m = 128 * 4
k = 256 * 4
n = 512 * 4

def get_inputs():
    A = torch.rand(batch_size, m, k)
    B = torch.rand(batch_size, k, n)
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

# ---- TritonGym KernelBench adapter (generated) ----
# Everything above this marker is KernelBench 3_Batched_matrix_multiplication.py at commit
# 423217d9fda91e0c2d67e4a43bf62f96f6d104f1, sha256 310fb3bdf4f69ea178a5b5868bf204e83196cba71e4750be3fbbcb68b78d37f7, unmodified (MIT License).
def kernelbench_reference(*inputs, **scalars):
    """Reference mode pytorch_eager: Model(*get_init_inputs()) applied to the case inputs."""
    return Model(*get_init_inputs())(*inputs, **scalars)
