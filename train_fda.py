import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets.gta_dataset import GTA5Dataset
from datasets.cityscapes_dataset import CityscapesDataset
from models.deeplabv3 import get_model
from utils.metric import StreamSegMetrics
from utils.transforms import get_transforms
import tqdm
import os
import numpy as np

def validate(model, loader, device):
    model.eval()
    metrics = StreamSegMetrics(19)
    
    with torch.no_grad():
        for images, labels, _ in tqdm.tqdm(loader, desc="Validating", leave=False):
            images = images.to(device)
            labels = labels.numpy()
            
            outputs = model(images)['out']
            preds = outputs.argmax(1).cpu().numpy()
            
            metrics.update(labels, preds)
            
    score = metrics.get_results()
    print(f"Validation - mIoU: {score['Mean IoU']:.4f}, Overall Acc: {score['Overall Acc']:.4f}")
    return score['Mean IoU']

def train_fda():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 4
    num_epochs = 10
    lr = 0.01
    fda_beta = 0.01 
    
    print(f"Starting FDA Training (beta={fda_beta}) on {device}...")

    # 1. Datasets
    target_set_style = CityscapesDataset(
        root_dir='/storages/liweile/CV/HW2/Cityscapes', 
        split='train',
        transform=transforms.ToTensor() 
    )
    
    train_set = GTA5Dataset(
        root_dir='/storages/liweile/CV/HW2/GTA5', 
        transform=get_transforms('train'),
        target_dataset=target_set_style,
        fda_beta=fda_beta
    )
    
    val_set = CityscapesDataset(
        root_dir='/storages/liweile/CV/HW2/Cityscapes', 
        split='val',
        transform=get_transforms('val')
    )
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # 2. Model
    model = get_model(num_classes=19).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # 3. Training Loop
    best_miou = 0.0
    os.makedirs('checkpoints', exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device).long()
            
            optimizer.zero_grad()
            outputs = model(images)['out']
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        scheduler.step()
        
        current_miou = validate(model, val_loader, device)
        
        if current_miou > best_miou:
            best_miou = current_miou
            torch.save(model.state_dict(), 'checkpoints/best_fda_model.pth')
            
        torch.save(model.state_dict(), 'checkpoints/fda_latest.pth')

if __name__ == '__main__':
    torch.manual_seed(42)
    np.random.seed(42)
    train_fda()
