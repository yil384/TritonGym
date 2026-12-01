import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs RMS Normalization.
    """
    def __init__(self, num_features: int, eps: float = 1e-5):
        """
        Initializes the RMSNorm layer.

        Args:
            num_features (int): Number of features in the input tensor.
            eps (float, optional): A small value added to the denominator to avoid division by zero. Defaults to 1e-5.
        """
        super(Model, self).__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies RMS Normalization to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

        Returns:
            torch.Tensor: Output tensor with RMS Normalization applied, same shape as input.
        """
        # Calculate the RMS along the feature dimension
        rms = torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.eps)

        # Normalize the input by dividing by the RMS
        return x / rms

batch_size = 112
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2)
    return [x]

def get_init_inputs():
    return [features]

# ---- TritonGym KernelBench adapter (generated) ----
# Everything above this marker is KernelBench 36_RMSNorm_.py at commit
# 423217d9fda91e0c2d67e4a43bf62f96f6d104f1, sha256 8f6ee1b9ee212f3cee1069eff2b7935482713c99596b1024801868065e5a2b1d, unmodified (MIT License).
def kernelbench_reference(*inputs, **scalars):
    """Reference mode pytorch_eager: Model(*get_init_inputs()) applied to the case inputs."""
    return Model(*get_init_inputs())(*inputs, **scalars)
