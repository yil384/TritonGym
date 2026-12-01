import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs L1 normalization.
    """
    def __init__(self):
        """
        Initializes the L1 normalization layer.
        """
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies L1 normalization to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (..., dim, ...).

        Returns:
            torch.Tensor: Output tensor with L1 normalization applied, same shape as input.
        """
        return x / torch.mean(torch.abs(x), dim=1, keepdim=True)

batch_size = 32768
# choose dim so total <2^31
dim = 65535

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []

# ---- TritonGym KernelBench adapter (generated) ----
# Everything above this marker is KernelBench 38_L1Norm_.py at commit
# 423217d9fda91e0c2d67e4a43bf62f96f6d104f1, sha256 02d29f98ba28001a4274fe713bf0b985ffc088aef1e83581ad11e4dbe239dfda, unmodified (MIT License).
def kernelbench_reference(*inputs, **scalars):
    """Reference mode pytorch_eager: Model(*get_init_inputs()) applied to the case inputs."""
    return Model(*get_init_inputs())(*inputs, **scalars)
