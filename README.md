# PyTorch Distributed Training Workshop

## 🎯 Overview

This workshop teaches distributed GPU training with PyTorch using **Python scripts** and **documentation notebooks**.

**Why scripts instead of notebook cells?**
- DDP/FSDP don't work well with Jupyter's multiprocessing
- Production code uses scripts, not notebooks
- Better learning for real-world workflows

---

## 📁 Repository Structure

```
parallel_gpu/
├── scripts/           # Runnable Python scripts
│   ├── 01_mnist_single_gpu.py
│   ├── 01_mnist_ddp.py
│   ├── 02_mnist_ddp_torchrun.py
│   ├── 08_cifar10_ddp_exercise.py
│   ├── 09_cifar10_single_gpu.py
│   ├── 09_cifar10_ddp_solution.py
│   └── 09_cifar10_fsdp_solution.py
├── notebooks/         # Documentation notebooks
│   ├── 00_workshop_intro.ipynb
│   ├── 01-06_*.ipynb (concept explanations)
│   ├── 08_pytorch_parallel_exercise.ipynb
│   └── 09_pytorch_parallel_solution.ipynb
├── docs/             # Additional documentation
│   └── SCRIPTS_GUIDE.md
├── requirements.txt  # Python dependencies
└── README.md        # This file
```

### Python Scripts (in `scripts/`)
| Script | Description | Usage |
|--------|-------------|-------|
| `01_mnist_single_gpu.py` | Single-GPU MNIST baseline | `python scripts/01_mnist_single_gpu.py` |
| `01_mnist_ddp.py` | DDP with manual multiprocessing | `python scripts/01_mnist_ddp.py` |
| `02_mnist_ddp_torchrun.py` | DDP with torchrun ⭐ | `torchrun --nproc_per_node=2 scripts/02_mnist_ddp_torchrun.py` |
| `08_cifar10_ddp_exercise.py` | DDP exercise template | `torchrun --nproc_per_node=2 scripts/08_cifar10_ddp_exercise.py` |
| `09_cifar10_single_gpu.py` | CIFAR-10 single-GPU | `python scripts/09_cifar10_single_gpu.py` |
| `09_cifar10_ddp_solution.py` | DDP complete solution | `torchrun --nproc_per_node=2 scripts/09_cifar10_ddp_solution.py` |
| `09_cifar10_fsdp_solution.py` | FSDP complete solution | `torchrun --nproc_per_node=2 scripts/09_cifar10_fsdp_solution.py` |

### Documentation Notebooks (in `notebooks/`)
Read these to understand concepts before running scripts!

---

## 🚀 Quick Start

### Prerequisites
```bash
# Install dependencies
pip install -r requirements.txt

# Verify setup (recommended!)
python verify_setup.py
```

### Run Your First Script

**1. Single-GPU Baseline (MNIST)**:
```bash
python scripts/01_mnist_single_gpu.py
```

**2. DDP Training (2 GPUs)**:
```bash
python scripts/01_mnist_ddp.py
```

**3. DDP with torchrun (Recommended)**:
```bash
torchrun --nproc_per_node=2 scripts/02_mnist_ddp_torchrun.py
```

---

## 📚 Learning Path

### 1. Start Here
- Read `notebooks/00_workshop_intro.ipynb` 
- Run `python scripts/01_mnist_single_gpu.py`
- Read `notebooks/01_pytorch_mnist_ddp_comparison.ipynb`
- Run `python scripts/01_mnist_ddp.py`

### 2. Learn torchrun
- Run `torchrun --nproc_per_node=2 scripts/02_mnist_ddp_torchrun.py`
- Read `notebooks/02_pytorch_mnist_torchrun_ddp.ipynb`

### 3. Practice
- Complete `scripts/08_cifar10_ddp_exercise.py`
- Check `scripts/09_cifar10_ddp_solution.py`

### 4. Advanced
- Run `scripts/09_cifar10_fsdp_solution.py`
- Compare DDP vs FSDP performance

---

## 🔑 Key Concepts

### DDP - DistributedDataParallel
- ✅ **Use for**: Most distributed training (< 1B params)
- 📊 **Speedup**: ~1.5-1.8x on 2 GPUs
- 💾 **Memory**: Full model on each GPU
- 🔧 **Effort**: 5 simple code changes

### FSDP - Fully Sharded Data Parallel
- ✅ **Use for**: Very large models (> 1B params)
- 📊 **Speedup**: Slightly slower than DDP for small models
- 💾 **Memory**: Model sharded across GPUs
- 🔧 **Effort**: Just 1 line different from DDP!

---

## 💻 Common Commands

```bash
# Run on 2 GPUs
torchrun --nproc_per_node=2 script.py

# Run on 4 GPUs
torchrun --nproc_per_node=4 script.py

# Use specific GPUs
CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 script.py

# Monitor GPUs
watch -n 1 nvidia-smi
```

---

## 📊 Expected Performance

### MNIST (Simple CNN)
| Method | Time | Speedup |
|--------|------|---------|
| Single GPU | ~42s | 1.0x |
| DDP (2 GPUs) | ~28s | 1.5x |

### CIFAR-10 (ResNet18)
| Method | Time | Speedup |
|--------|------|---------|
| Single GPU | ~67s | 1.0x |
| DDP (2 GPUs) | ~38s | 1.75x |
| FSDP (2 GPUs) | ~42s | 1.6x |

---

## 🐛 Troubleshooting

**No NCCL backend**:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

**Address already in use**:
```python
# In script, try different port
os.environ['MASTER_PORT'] = '12356'
```

**Out of memory**:
```python
# Reduce batch size
BATCH_SIZE = 64
```

---

## 🎓 What You'll Learn

- ✅ Convert PyTorch models to DDP
- ✅ Use `torchrun` for distributed training
- ✅ Choose between DDP and FSDP
- ✅ Debug distributed training issues
- ✅ Measure and optimize performance

---

**Happy Distributed Training!** 🚀
