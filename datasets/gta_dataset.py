import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from torchvision import transforms
from utils.fda_utils import spectral_transfer

class GTA5Dataset(Dataset):
    def __init__(self, root_dir, transform=None, target_dataset=None, fda_beta=0.0):
        self.root_dir = root_dir
        self.transform = transform
        self.target_dataset = target_dataset # For FDA
        self.fda_beta = fda_beta
        
        self.images_dir = os.path.join(root_dir, 'images')
        self.labels_dir = os.path.join(root_dir, 'labels')
        self.ids = [f.split('.')[0] for f in os.listdir(self.images_dir) if f.endswith('.png')]
        
        # Standard Cityscapes mapping (GTA5 uses same mapping usually)
        self.id_to_trainid = {
            7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5,
            19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12,
            26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18
        }

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        img_id = self.ids[index]
        image = Image.open(os.path.join(self.images_dir, f'{img_id}.png')).convert('RGB')
        label = Image.open(os.path.join(self.labels_dir, f'{img_id}.png'))

        # Apply FDA if target dataset is provided
        if self.target_dataset and self.fda_beta > 0:
            # Sample a random target image
            target_idx = np.random.randint(len(self.target_dataset))
            target_img, _ = self.target_dataset[target_idx] # Assume target returns (img, path/dummy)
            
            # Convert to tensor for FDA
            t_img = transforms.ToTensor()(image)
            t_tgt = target_img # Assume target_dataset returns tensor or convert here
            
            # Apply FDA
            stylized_img = spectral_transfer(t_img, t_tgt, self.fda_beta)
            image = transforms.ToPILImage()(stylized_img)

        # Map Label
        label = np.array(label)
        label_copy = 255 * np.ones(label.shape, dtype=np.uint8)
        for k, v in self.id_to_trainid.items():
            label_copy[label == k] = v
        label = Image.fromarray(label_copy)

        if self.transform:
            # Note: transform should handle both image and label (e.g. random crop)
            # For simplicity here, assuming standard transforms that split img/lbl
            image, label = self.transform(image, label)

        return image, label