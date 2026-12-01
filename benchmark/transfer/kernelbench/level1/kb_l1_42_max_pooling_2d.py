import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs Max Pooling 2D.
    """
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        """
        Initializes the Max Pooling 2D layer.

        Args:
            kernel_size (int): Size of the pooling window.
            stride (int): Stride of the pooling window.
            padding (int): Padding to be applied before pooling.
            dilation (int): Spacing between kernel elements.
        """
        super(Model, self).__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Max Pooling 2D to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).

        Returns:
            torch.Tensor: Output tensor after Max Pooling 2D, shape (batch_size, channels, pooled_height, pooled_width).
        """
        return self.maxpool(x)

batch_size = 32
channels = 64
height = 512
width = 512
kernel_size = 4
stride = 1
padding = 1
dilation = 1

def get_inputs():
    x = torch.rand(batch_size, channels, height, width)
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation]


# ---- TritonGym KernelBench adapter (generated) ----
# Everything above this marker is KernelBench 42_Max_Pooling_2D.py at commit
# 423217d9fda91e0c2d67e4a43bf62f96f6d104f1, sha256 615a5a6d6baa0d13774cc17b305dd0588625e13a829bdef16395f5cd101e06bc, unmodified (MIT License).
def kernelbench_reference(*inputs, **scalars):
    """Reference mode pytorch_eager: Model(*get_init_inputs()) applied to the case inputs."""
    return Model(*get_init_inputs())(*inputs, **scalars)
