import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torchvision import transforms
from datasets.gta_dataset import GTA5Dataset
from datasets.cityscapes_dataset import CityscapesDataset
from models.deeplabv3 import get_model
from utils.metric import StreamSegMetrics
from utils.transforms import get_transforms
import tqdm
import os
import numpy as np
from PIL import Image

class PseudoCityscapesDataset(Dataset):
    """
    Dataset class for loading Cityscapes images with generated pseudo-labels.
    """
    def __init__(self, root_dir, pseudo_label_dir, transform=None):
        self.root_dir = root_dir
        self.pseudo_label_dir = pseudo_label_dir
        self.transform = transform
        self.split = 'train'
        
        self.images_dir = os.path.join(root_dir, self.split, 'images')
        self.images = [f for f in os.listdir(self.images_dir) if f.endswith('.png')]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_name = self.images[index]
        
        # 1. Load Image
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # 2. Load Pseudo Label
        lbl_path = os.path.join(self.pseudo_label_dir, img_name)
        if not os.path.exists(lbl_path):
             # For robustness, skip or error. Here we assume consistency.
             raise FileNotFoundError(f"Pseudo label not found for {img_name} at {lbl_path}")
             
        label = Image.open(lbl_path)
        
        # 3. Transform
        if self.transform:
            image, label = self.transform(image, label)
            
        return image, label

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

def train_self():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 4
    num_epochs = 10
    lr = 0.001 
    fda_beta = 0.01
    
    pseudo_label_dir = 'pseudo_labels'
    if not os.path.exists(pseudo_label_dir):
        print(f"Error: {pseudo_label_dir} does not exist. Please run generate_pseudo.py first.")
        return

    print(f"Starting Self-Training on {device}...")

    # 1. Datasets
    
    # A. Labeled GTA5 (Source) + FDA
    target_set_style = CityscapesDataset(
        root_dir='/storages/liweile/CV/HW2/Cityscapes', 
        split='train',
        transform=transforms.ToTensor()
    )
    
    gta_dataset = GTA5Dataset(
        root_dir='/storages/liweile/CV/HW2/GTA5', 
        transform=get_transforms('train'),
        target_dataset=target_set_style,
        fda_beta=fda_beta
    )
    
    # B. Pseudo-Labeled Cityscapes (Target)
    pseudo_dataset = PseudoCityscapesDataset(
        root_dir='/storages/liweile/CV/HW2/Cityscapes',
        pseudo_label_dir=pseudo_label_dir,
        transform=get_transforms('train')
    )
    
    # C. Mixed Dataset
    mixed_set = ConcatDataset([gta_dataset, pseudo_dataset])
    
    # D. Validation
    val_set = CityscapesDataset(
        root_dir='/storages/liweile/CV/HW2/Cityscapes', 
        split='val',
        transform=get_transforms('val')
    )
    
    train_loader = DataLoader(mixed_set, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # 2. Model
    model = get_model(num_classes=19).to(device)
    
    # Load best model from FDA stage
    checkpoint_path = 'checkpoints/best_fda_model.pth'
    if os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}...")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print(f"Warning: {checkpoint_path} not found. Starting from ImageNet pretrained.")

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # 3. Loop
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
            torch.save(model.state_dict(), 'checkpoints/best_self_model.pth')
            
        torch.save(model.state_dict(), 'checkpoints/self_latest.pth')

if __name__ == '__main__':
    torch.manual_seed(42)
    np.random.seed(42)
    train_self()
