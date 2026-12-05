"""Image preprocessing for the ViT base model."""

from torchvision import transforms as T

IMAGE_SIZE = 224  # ViT-base-patch16-224 expects 224x224 inputs
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Deterministic preprocessing for validation, test, prediction and score extraction.
eval_transform = T.Compose(
    [
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

# Light augmentation for training only.
train_transform = T.Compose(
    [
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)
