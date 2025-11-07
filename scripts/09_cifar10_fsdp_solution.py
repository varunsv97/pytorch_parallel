"""
CIFAR-10 FSDP Solution
======================
Complete solution showing FSDP implementation.

Usage:
    torchrun --nproc_per_node=2 09_cifar10_fsdp_solution.py
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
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
    # 1. Initialize distributed training (same as DDP)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    
    if rank == 0:
        print(f"Training with FSDP on {world_size} GPUs")
    
    # 2. Data loading with DistributedSampler (same as DDP)
    train_dataset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform_test)
    
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2)
    
    # 3. Model setup with FSDP (ONLY DIFFERENCE from DDP!)
    model = SimpleResNet18().to(local_rank)
    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=local_rank
    )
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss().to(local_rank)
    
    # 4. Training loop (same as DDP)
    if rank == 0:
        print(f"\nStarting training for {EPOCHS} epochs...")
        start_time = time.time()
    
    for epoch in range(EPOCHS):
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
        print(f"FSDP Training Complete!")
        print(f"Training Time ({world_size} GPUs): {train_time:.2f} seconds")
        print(f"Test Accuracy: {accuracy:.2f}%")
        print(f"{'='*60}\n")
    
    # 5. Cleanup (same as DDP)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
