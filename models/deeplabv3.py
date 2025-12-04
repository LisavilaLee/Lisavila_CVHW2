import torch.nn as nn
import torchvision.models.segmentation as segmentation

def get_model(num_classes=19):
    """
    Returns a DeepLabV3+ model with ResNet50 backbone.
    """
    # Use torchvision's DeepLabV3 ResNet50
    model = segmentation.deeplabv3_resnet50(pretrained=True)
    
    # Replace the classifier head for 19 classes
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1), stride=(1, 1))
    
    # Aux classifier is used by default in torchvision models
    model.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1), stride=(1, 1))
    
    return model

