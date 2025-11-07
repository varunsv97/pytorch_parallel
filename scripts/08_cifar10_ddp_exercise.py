"""
CIFAR-10 Training Exercise - DDP Template
==========================================
Complete the TODO sections to make this work with DDP!

Usage:
    torchrun --nproc_per_node=2 08_cifar10_ddp_exercise.py

Hints:
    - Look at 02_mnist_ddp_torchrun.py for reference
    - Remember the 5 key DDP changes!
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
# TODO 1: Add missing imports for DDP
# Hint: You need dist, DDP, and DistributedSampler


from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Configuration
BATCH_SIZE = 128
EPOCHS = 2
DATA_DIR = './data'

# Model Definition
class SimpleResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        model = models.resnet18(num_classes=10)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        self.model = model
    
    def forward(self, x):
        return self.model(x)

# Data transforms
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

def main():
    # TODO 2: Initialize distributed training
    # Hint: Get rank, local_rank, world_size from environment
    # Hint: Call dist.init_process_group("nccl")
    # Hint: Call torch.cuda.set_device(local_rank)
    
    
    
    # Data loading
    train_dataset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform_test)
    
    # TODO 3: Create DistributedSampler
    # Hint: train_sampler = DistributedSampler(train_dataset, num_replicas=?, rank=?, shuffle=True)
    train_sampler = None  # Replace this!
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        sampler=train_sampler,  # Use sampler, NOT shuffle!
        num_workers=2
    )
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2)
    
    # TODO 4: Wrap model with DDP
    # Hint: First move to device using local_rank
    # Hint: Then wrap with DDP(model, device_ids=[local_rank])
    model = SimpleResNet18()  # Add .to(?) and DDP wrapper!
    
    
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # TODO 5: Complete the training loop
    # Hint: Set epoch on sampler before each epoch
    # Hint: Use local_rank for .to() calls
    # Hint: Only rank 0 should print
    
    for epoch in range(EPOCHS):
        # TODO: train_sampler.set_epoch(?)
        
        model.train()
        total_loss = 0
        
        for data, target in train_loader:
            # TODO: Move data to correct device using local_rank
            data, target = data.to(?), target.to(?)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # TODO: Only print from rank 0
        # if rank == ?:
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
    
    # TODO: Add cleanup
    # dist.destroy_process_group()

if __name__ == "__main__":
    main()
