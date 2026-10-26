import platform
import torch
import torchvision
import yaml
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CPU: available; MPS:", torch.backends.mps.is_available(), "; CUDA:", torch.cuda.is_available())
