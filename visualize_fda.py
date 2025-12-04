import torch
from torchvision import transforms
from datasets.gta_dataset import GTA5Dataset
from datasets.cityscapes_dataset import CityscapesDataset
from utils.fda_utils import spectral_transfer
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

def visualize_fda_effect():
    # Setup paths
    gta_root = '/storages/liweile/CV/HW2/GTA5'
    city_root = '/storages/liweile/CV/HW2/Cityscapes'
    
    # Load one Source Image
    gta_dataset = GTA5Dataset(root_dir=gta_root, transform=None)
    src_img, _ = gta_dataset[0] # PIL Image
    
    # Load one Target Image
    city_dataset = CityscapesDataset(root_dir=city_root, split='train', transform=None)
    tgt_img, _ = city_dataset[0] # PIL Image
    
    # Prepare for FDA
    tfs = transforms.ToTensor()
    src_tensor = tfs(src_img)
    tgt_tensor = tfs(tgt_img)
    
    # Apply FDA
    beta = 0.01
    stylized_tensor = spectral_transfer(src_tensor, tgt_tensor, beta=beta)
    
    # Convert back to PIL/Numpy for plotting
    stylized_img = transforms.ToPILImage()(stylized_tensor)
    
    # Plot
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    
    ax[0].imshow(src_img)
    ax[0].set_title("Source (GTA5)")
    ax[0].axis('off')
    
    ax[1].imshow(tgt_img)
    ax[1].set_title("Target Style (Cityscapes)")
    ax[1].axis('off')
    
    ax[2].imshow(stylized_img)
    ax[2].set_title(f"Stylized Source (beta={beta})")
    ax[2].axis('off')
    
    os.makedirs('results_fda', exist_ok=True)
    save_path = 'results_fda/fda_visualization.png'
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"FDA visualization saved to {save_path}")

if __name__ == '__main__':
    visualize_fda_effect()

