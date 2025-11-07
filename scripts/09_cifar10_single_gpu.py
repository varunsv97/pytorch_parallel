"""
Single-GPU CIFAR-10 Baseline
=============================
Single-GPU baseline for comparing with DDP and FSDP.

Usage:
    python 09_cifar10_single_gpu.py
"""

import time
import torch
import torch.nn as nn
import torch.optim as optim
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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")
    
    # Data loading
    train_dataset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2)
    
    # Model setup
    model = SimpleResNet18().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # Training
    print(f"\nStarting single-GPU training for {EPOCHS} epochs...")
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")
    
    train_time = time.time() - start_time
    
    # Evaluation
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    accuracy = 100 * correct / total
    
    print(f"\n{'='*60}")
    print(f"Single-GPU Training Complete!")
    print(f"Training Time: {train_time:.2f} seconds")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
