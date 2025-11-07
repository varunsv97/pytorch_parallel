"""
DDP MNIST Training with Manual Multiprocessing
===============================================
This script demonstrates DDP training using manual process spawning.

Usage:
    python 01_mnist_ddp.py

Requirements:
    - 2 GPUs available
    - PyTorch with CUDA support
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms

# Configuration
BATCH_SIZE = 128
EPOCHS = 2
DATA_DIR = './data'

# Model Definition
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def setup_ddp(rank, world_size):
    """Initialize the distributed environment"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup_ddp():
    """Clean up the distributed environment"""
    dist.destroy_process_group()

def ddp_train_worker(rank, world_size, return_dict):
    """DDP training worker for each GPU"""
    # Setup distributed training
    setup_ddp(rank, world_size)
    torch.cuda.set_device(rank)
    
    # Data loading with DistributedSampler
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler)
    
    # Model setup with DDP
    model = SimpleCNN().to(rank)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss().to(rank)
    
    # Training loop
    if rank == 0:
        print(f"\nStarting DDP training on {world_size} GPUs for {EPOCHS} epochs...")
        start_time = time.time()
    
    for epoch in range(EPOCHS):
        # Important: set epoch for proper shuffling
        train_sampler.set_epoch(epoch)
        
        model.train()
        total_loss = 0
        
        for data, target in train_loader:
            data, target = data.to(rank), target.to(rank)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Only rank 0 prints
        if rank == 0:
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")
    
    if rank == 0:
        train_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"DDP Training Complete!")
        print(f"Training Time ({world_size} GPUs): {train_time:.2f} seconds")
        print(f"{'='*60}\n")
        return_dict['time_ddp'] = train_time
    
    cleanup_ddp()

def main():
    world_size = 2  # Number of GPUs
    
    mp.set_start_method('spawn', force=True)
    manager = mp.Manager()
    return_dict = manager.dict()
    
    processes = []
    for rank in range(world_size):
        p = mp.Process(target=ddp_train_worker, args=(rank, world_size, return_dict))
        p.start()
        processes.append(p)
    
    for p in processes:
        p.join()
    
    if 'time_ddp' in return_dict:
        print(f"Total DDP time: {return_dict['time_ddp']:.2f} seconds")

if __name__ == "__main__":
    main()
