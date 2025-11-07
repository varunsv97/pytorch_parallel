# Repository Structure

```
parallel_gpu/
│
├── 📖 README.md              # Main documentation
├── 🚀 QUICKSTART.md          # Quick start guide
├── 📦 requirements.txt       # Python dependencies
├── 🚫 .gitignore            # Git ignore rules
│
├── 📂 scripts/              # ⭐ Runnable Python scripts
│   ├── 01_mnist_single_gpu.py          # MNIST baseline
│   ├── 01_mnist_ddp.py                 # DDP manual
│   ├── 02_mnist_ddp_torchrun.py        # DDP with torchrun
│   ├── 08_cifar10_ddp_exercise.py      # Exercise template
│   ├── 09_cifar10_single_gpu.py        # CIFAR-10 baseline
│   ├── 09_cifar10_ddp_solution.py      # DDP solution
│   └── 09_cifar10_fsdp_solution.py     # FSDP solution
│
├── 📂 notebooks/            # 📚 Documentation notebooks
│   ├── 00_workshop_intro.ipynb
│   ├── 01_pytorch_mnist_ddp_comparison.ipynb
│   ├── 02_pytorch_mnist_torchrun_ddp.ipynb
│   ├── 03_pytorch_mnist_ddp_line_by_line.ipynb
│   ├── 04_pytorch_mnist_fsdp2_line_by_line.ipynb
│   ├── 05_pytorch_mnist_fsdp2_torchrun.ipynb
│   ├── 06_pytorch_mnist_ddp_vs_fsdp2.ipynb
│   ├── 08_pytorch_parallel_exercise.ipynb
│   └── 09_pytorch_parallel_solution.ipynb
│
└── 📂 docs/                 # 📄 Additional documentation
    └── SCRIPTS_GUIDE.md
```

## File Count Summary

- **7 Python scripts** (ready to run)
- **9 Jupyter notebooks** (documentation)
- **4 markdown files** (guides)
- **1 requirements file** (dependencies)

## What to Read

1. **README.md** - Overview and full documentation
2. **QUICKSTART.md** - Get started in minutes
3. **docs/SCRIPTS_GUIDE.md** - Script usage details

## What to Run

All scripts are in `scripts/` directory!

```bash
# Start here
python scripts/01_mnist_single_gpu.py

# Then try DDP
torchrun --nproc_per_node=2 scripts/02_mnist_ddp_torchrun.py
```

---

**Clean, organized, and ready to use!** ✨
