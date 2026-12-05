import os

from PIL import Image, ImageOps
from torch.utils.data import Dataset

from peftkit.utilities import transformations

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def is_image_file(name):
    return not os.path.basename(name).startswith(".") and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def load_image(path):
    """Open an image as RGB, applying the camera's EXIF rotation so phone photos aren't sideways."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


class ImageDataset(Dataset):
    """Images laid out as root_dir/<class_name>/<image>. Class labels follow sorted folder order,
    and images are listed in sorted order, so two instances over the same folder line up index for index."""

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform if transform is not None else transformations
        self.image_paths = []
        self.labels = []
        self.classes = sorted(
            folder for folder in os.listdir(root_dir)
            if not folder.startswith(".") and os.path.isdir(os.path.join(root_dir, folder))
        )

        for label_idx, class_folder in enumerate(self.classes):
            class_folder_path = os.path.join(root_dir, class_folder)
            # Skip non-image files such as .DS_Store, which PIL cannot open.
            for img_name in sorted(os.listdir(class_folder_path)):
                if is_image_file(img_name):
                    self.image_paths.append(os.path.join(class_folder_path, img_name))
                    self.labels.append(label_idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = load_image(self.image_paths[idx])
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]
