import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs a LogSoftmax activation.
    """
    def __init__(self, dim: int = 1):
        super(Model, self).__init__()
        self.dim = dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies LogSoftmax activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, dim).

        Returns:
            torch.Tensor: Output tensor with LogSoftmax applied, same shape as input.
        """
        return torch.log_softmax(x, dim=self.dim)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed

# ---- TritonGym KernelBench adapter (generated) ----
# Everything above this marker is KernelBench 24_LogSoftmax.py at commit
# 423217d9fda91e0c2d67e4a43bf62f96f6d104f1, sha256 2aa5cac0c12474ed17fad018fee6ccbb09ca7d200ece7981bb8a608200b81fb8, unmodified (MIT License).
def kernelbench_reference(*inputs, **scalars):
    """Reference mode pytorch_eager: Model(*get_init_inputs()) applied to the case inputs."""
    return Model(*get_init_inputs())(*inputs, **scalars)
