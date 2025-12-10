import torch
import sys

print(f"Python: {sys.version}")
try:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA is NOT available.")
except ImportError:
    print("PyTorch not installed yet.")
