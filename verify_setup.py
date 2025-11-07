#!/usr/bin/env python3
"""
Quick setup verification script.
Run this to ensure everything is configured correctly.
"""

import sys

def check_pytorch():
    """Check PyTorch installation"""
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__} installed")
        return True
    except ImportError:
        print("❌ PyTorch not found. Run: pip install torch")
        return False

def check_torchvision():
    """Check torchvision installation"""
    try:
        import torchvision
        print(f"✅ torchvision {torchvision.__version__} installed")
        return True
    except ImportError:
        print("❌ torchvision not found. Run: pip install torchvision")
        return False

def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            print(f"✅ CUDA available with {gpu_count} GPU(s)")
            for i in range(gpu_count):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            return True
        else:
            print("⚠️  CUDA not available (CPU mode only)")
            return False
    except:
        return False

def check_nccl():
    """Check NCCL backend for distributed training"""
    try:
        import torch
        if torch.distributed.is_nccl_available():
            print("✅ NCCL backend available for distributed training")
            return True
        else:
            print("⚠️  NCCL backend not available")
            return False
    except:
        print("⚠️  Cannot check NCCL availability")
        return False

def main():
    print("="*60)
    print("PyTorch Distributed Training Setup Check")
    print("="*60)
    print()
    
    all_ok = True
    
    # Essential checks
    all_ok &= check_pytorch()
    all_ok &= check_torchvision()
    
    # Optional but recommended
    check_cuda()
    check_nccl()
    
    print()
    print("="*60)
    if all_ok:
        print("✅ Setup complete! Ready to run scripts.")
        print()
        print("Try: python scripts/01_mnist_single_gpu.py")
    else:
        print("❌ Some dependencies missing. Install with:")
        print("   pip install -r requirements.txt")
    print("="*60)

if __name__ == "__main__":
    main()
