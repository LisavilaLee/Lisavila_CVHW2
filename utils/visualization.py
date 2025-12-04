import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Cityscapes palette (approximate)
palette = [
    128, 64, 128, 244, 35, 232, 70, 70, 70, 102, 102, 156, 190, 153, 153, 153, 153, 153,
    250, 170, 30, 220, 220, 0, 107, 142, 35, 152, 251, 152, 70, 130, 180, 220, 20, 60, 255, 0, 0, 0, 0, 142, 0, 0, 70, 0, 60, 100, 0, 80, 100, 0, 80
]
# Ensure 256*3 length
palette += [0] * (768 - len(palette))

def colorize_mask(mask):
    # mask: 2D numpy array
    new_mask = Image.fromarray(mask.astype(np.uint8)).convert('P')
    new_mask.putpalette(palette)
    return new_mask

def visualize_prediction(image, pred, gt, save_path):
    # image: Tensor [C, H, W] -> [H, W, C] numpy
    # pred: [H, W] numpy
    # gt: [H, W] numpy
    
    if hasattr(image, 'cpu'):
        image = image.cpu().permute(1, 2, 0).numpy()
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(image)
    ax[0].set_title("Input")
    ax[0].axis('off')
    
    ax[1].imshow(colorize_mask(gt))
    ax[1].set_title("Ground Truth")
    ax[1].axis('off')
    
    ax[2].imshow(colorize_mask(pred))
    ax[2].set_title("Prediction")
    ax[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
