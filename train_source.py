import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets.gta_dataset import GTA5Dataset
from datasets.cityscapes_dataset import CityscapesDataset
from models.deeplabv3 import get_model
from utils.metric import StreamSegMetrics
from utils.transforms import get_transforms
from utils.visualization import visualize_prediction
import tqdm
import os
import numpy as np

def validate(model, loader, device, epoch=0, save_viz=False):
    model.eval()
    metrics = StreamSegMetrics(19)
    
    viz_count = 0
    os.makedirs('results_source', exist_ok=True)

    with torch.no_grad():
        for images, labels, img_names in tqdm.tqdm(loader, desc="Validating", leave=False):
            images = images.to(device)
            labels = labels.numpy()
            
            outputs = model(images)['out']
            preds = outputs.argmax(1).cpu().numpy()
            
            metrics.update(labels, preds)
            
            # Visualize 3 examples
            if save_viz and viz_count < 3:
                for i in range(len(images)):
                    if viz_count < 3:
                        visualize_prediction(
                            images[i], 
                            preds[i], 
                            labels[i], 
                            f'results_source/epoch_{epoch}_{img_names[i]}'
                        )
                        viz_count += 1

    score = metrics.get_results()
    print(f"Validation - mIoU: {score['Mean IoU']:.4f}, Overall Acc: {score['Overall Acc']:.4f}")
    return score['Mean IoU']

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 4
    
    # 1. Dataset
    train_set = GTA5Dataset(
        root_dir='/storages/liweile/CV/HW2/GTA5', 
        transform=get_transforms('train')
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
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # 3. Loop
    os.makedirs('checkpoints', exist_ok=True)
    best_miou = 0.0

    for epoch in range(10):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch+1}/10")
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
        
        # Validation
        current_miou = validate(model, val_loader, device, epoch=epoch, save_viz=(epoch==9))
        
        if current_miou > best_miou:
            best_miou = current_miou
            torch.save(model.state_dict(), 'checkpoints/best_source_model.pth')
            
        torch.save(model.state_dict(), f'checkpoints/source_latest.pth')

if __name__ == '__main__':
    torch.manual_seed(42)
    np.random.seed(42)
    train()
