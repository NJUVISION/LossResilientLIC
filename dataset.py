import os
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class FastImageFolder(Dataset):
    """Fast drop-in replacement for compressai.datasets.ImageFolder using os.scandir
    (avoids 20k+ per-file stat() syscalls over network filesystems like NFS/GPFS)."""

    def __init__(self, root, transform=None, split="train"):
        splitdir = Path(root) / split
        if not splitdir.is_dir():
            raise RuntimeError(f'Missing directory "{splitdir}"')

        self.samples = sorted(
            Path(entry.path)
            for entry in os.scandir(splitdir)
            if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMG_EXTENSIONS
        )
        self.transform = transform

    def __getitem__(self, index):
        img = Image.open(self.samples[index]).convert("RGB")
        if self.transform:
            return self.transform(img)
        return img

    def __len__(self):
        return len(self.samples)


def get_dataloader(config):
    train_transforms = transforms.Compose(
        [transforms.RandomCrop(config['patchsize'], pad_if_needed=True), transforms.ToTensor()]
    )
    train_dataset = FastImageFolder(config['trainset'], split="train", transform=train_transforms)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config['batchsize'],
        num_workers=config['worker_num'],
        shuffle=True,
        pin_memory=True,
        drop_last=True,
    )

    test_transforms = transforms.Compose(
        [transforms.CenterCrop(config['patchsize']), transforms.ToTensor()]
    )
    test_dataset = FastImageFolder(config['trainset'], split="test", transform=test_transforms)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config['batchsize_test'],
        num_workers=config['worker_num'],
        shuffle=False,
        pin_memory=True,
        drop_last=True,
    )

    return train_dataloader, test_dataloader
