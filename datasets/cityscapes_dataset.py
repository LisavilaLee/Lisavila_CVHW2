import os
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class CityscapesDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        self.images_dir = os.path.join(root_dir, split, 'images')
        self.images = [f for f in os.listdir(self.images_dir) if f.endswith('.png')]
        
        if split == 'val':
            self.labels_dir = os.path.join(root_dir, split, 'labels')
            self.id_to_trainid = {
                7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5,
                19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12,
                26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18
            }

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_name = self.images[index]
        image = Image.open(os.path.join(self.images_dir, img_name)).convert('RGB')
        
        if self.split == 'val':
            lbl_name = img_name.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
            label = Image.open(os.path.join(self.labels_dir, lbl_name))
            
            # Map Label
            label = np.array(label)
            label_copy = 255 * np.ones(label.shape, dtype=np.uint8)
            for k, v in self.id_to_trainid.items():
                label_copy[label == k] = v
            label = Image.fromarray(label_copy)
            
            if self.transform:
                image, label = self.transform(image, label)
            return image, label, img_name
        
        # For train (unlabeled)
        if self.transform:
             image = self.transform(image) # Only transform image
        
        return image, img_name