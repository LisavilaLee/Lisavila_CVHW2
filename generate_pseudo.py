import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets.cityscapes_dataset import CityscapesDataset
from models.deeplabv3 import get_model
from PIL import Image
import numpy as np
import os
import tqdm

def generate_labels():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Model
    model = get_model(num_classes=19).to(device)
    checkpoint_path = 'checkpoints/best_fda_model.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: {checkpoint_path} not found. Please run train_fda.py first.")
        return

    print(f"Loading model from {checkpoint_path}...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    
    # 2. Dataset (Unlabeled Train)
    # We only need ToTensor/Normalize here. 
    # But CityscapesDataset(split='train') usually returns just PIL images or tensor if transformed.
    # Let's use a simple transform to tensor + normalize manually or reuse JointTransform in 'val' mode (but ignore label)
    # Actually, for generation, we just need the image.
    # Let's use standard transforms.
    
    tfs = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = CityscapesDataset(
        root_dir='/storages/liweile/CV/HW2/Cityscapes', 
        split='train',
        transform=tfs
    )
    
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    
    threshold = 0.9
    save_dir = 'pseudo_labels'
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Generating pseudo labels for {len(dataset)} images...")
    
    with torch.no_grad():
        for image, img_name in tqdm.tqdm(loader):
            image = image.to(device)
            
            # Forward
            output = model(image)['out'] # [1, 19, H, W]
            probs = torch.softmax(output, dim=1)
            max_probs, preds = torch.max(probs, dim=1) # [1, H, W]
            
            # Thresholding
            preds[max_probs < threshold] = 255 # Ignore index
            
            # Save
            pred_np = preds.squeeze().cpu().numpy().astype(np.uint8)
            
            # img_name is a tuple ('filename.png',)
            name = img_name[0]
            save_path = os.path.join(save_dir, name)
            
            Image.fromarray(pred_np).save(save_path)
            
    print("Pseudo label generation complete.")

if __name__ == '__main__':
    generate_labels()
