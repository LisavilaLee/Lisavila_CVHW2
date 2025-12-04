import torch
from torchvision import transforms
import numpy as np
from PIL import Image

class JointTransform:
    """
    Transform that handles both image and label (e.g., for geometric transforms).
    """
    def __init__(self, mode='train', crop_size=(512, 1024)):
        self.mode = mode
        self.crop_size = crop_size
        # ImageNet normalization
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def __call__(self, image, label):
        # image: PIL Image, label: PIL Image or None
        
        if self.mode == 'train' and label is not None:
            # Random Horizontal Flip
            if np.random.random() > 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                label = label.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Convert to Tensor
        image = transforms.ToTensor()(image)
        
        # Normalize
        image = transforms.Normalize(self.mean, self.std)(image)
        
        if label is not None:
            # Label to Tensor (Long), values are 0-18 and 255
            label = torch.from_numpy(np.array(label)).long()
            return image, label
        
        return image

def get_transforms(mode='train'):
    return JointTransform(mode=mode)

