# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Verify Setup
```bash
python verify_setup.py
```

This will check:
- ✅ PyTorch installation
- ✅ GPU availability
- ✅ NCCL backend for distributed training

### Step 3: Run Your First Script
```bash
# Single GPU (baseline)
python scripts/01_mnist_single_gpu.py

# 2 GPUs with DDP
torchrun --nproc_per_node=2 scripts/02_mnist_ddp_torchrun.py
```

---

## 📚 Workshop Flow

1. **Read** → `notebooks/00_workshop_intro.ipynb`
2. **Run** → `python scripts/01_mnist_single_gpu.py`
3. **Learn** → `notebooks/01_pytorch_mnist_ddp_comparison.ipynb`
4. **Try DDP** → `torchrun --nproc_per_node=2 scripts/02_mnist_ddp_torchrun.py`
5. **Practice** → Complete `scripts/08_cifar10_ddp_exercise.py`
6. **Compare** → Run all CIFAR-10 scripts (single-GPU, DDP, FSDP)

---

## 💻 Essential Commands

```bash
# Run on 2 GPUs
torchrun --nproc_per_node=2 scripts/SCRIPT_NAME.py

# Run on 4 GPUs
torchrun --nproc_per_node=4 scripts/SCRIPT_NAME.py

# Use specific GPUs (e.g., only GPU 0 and 2)
CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 scripts/SCRIPT_NAME.py

# Monitor GPU usage
watch -n 1 nvidia-smi
```

---

## 📊 Expected Results

### MNIST (Simple CNN)
- Single GPU: ~42s
- DDP (2 GPUs): ~28s
- **Speedup: 1.5x**

### CIFAR-10 (ResNet18)
- Single GPU: ~67s
- DDP (2 GPUs): ~38s
- FSDP (2 GPUs): ~42s
- **DDP Speedup: 1.75x**

---

## 🎯 All Scripts at a Glance

| Script | Command | What it does |
|--------|---------|--------------|
| `01_mnist_single_gpu.py` | `python scripts/01_mnist_single_gpu.py` | Baseline training |
| `01_mnist_ddp.py` | `python scripts/01_mnist_ddp.py` | DDP manual |
| `02_mnist_ddp_torchrun.py` | `torchrun --nproc_per_node=2 scripts/02_mnist_ddp_torchrun.py` | DDP modern ⭐ |
| `08_cifar10_ddp_exercise.py` | `torchrun --nproc_per_node=2 scripts/08_cifar10_ddp_exercise.py` | Practice DDP |
| `09_cifar10_single_gpu.py` | `python scripts/09_cifar10_single_gpu.py` | CIFAR-10 baseline |
| `09_cifar10_ddp_solution.py` | `torchrun --nproc_per_node=2 scripts/09_cifar10_ddp_solution.py` | DDP solution |
| `09_cifar10_fsdp_solution.py` | `torchrun --nproc_per_node=2 scripts/09_cifar10_fsdp_solution.py` | FSDP solution |

---

**That's it! Start training on multiple GPUs!** 🎉
