"""
DDP MNIST Training with torchrun
=================================
This script demonstrates DDP training using torchrun launcher.
This is the RECOMMENDED way to run distributed training.

Usage:
    torchrun --nproc_per_node=2 02_mnist_ddp_torchrun.py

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

def main():
    # Get rank and world_size from environment variables (set by torchrun)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    
    # Initialize process group
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    
    if rank == 0:
        print(f"Training with DDP on {world_size} GPUs using torchrun")
    
    # Data loading with DistributedSampler
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    
    # Model setup with DDP
    model = SimpleCNN().to(local_rank)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss().to(local_rank)
    
    # Training loop
    if rank == 0:
        print(f"\nStarting training for {EPOCHS} epochs...")
        start_time = time.time()
    
    for epoch in range(EPOCHS):
        # Important: set epoch for proper shuffling
        train_sampler.set_epoch(epoch)
        
        model.train()
        total_loss = 0
        
        for data, target in train_loader:
            data, target = data.to(local_rank), target.to(local_rank)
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
        
        # Evaluation
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(local_rank), target.to(local_rank)
                output = model(data)
                _, predicted = torch.max(output, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        accuracy = 100 * correct / total
        
        print(f"\n{'='*60}")
        print(f"DDP Training Complete!")
        print(f"Training Time ({world_size} GPUs): {train_time:.2f} seconds")
        print(f"Test Accuracy: {accuracy:.2f}%")
        print(f"{'='*60}\n")
    
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
