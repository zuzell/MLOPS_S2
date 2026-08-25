import os
import numpy as np
import torch
from PIL import Image
from torch import optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class MNISTdata(Dataset):
    def __init__(self, data, targets, transform=None):
        self.data = data
        self.targets = torch.LongTensor(targets)
        self.transform = transform

    def __getitem__(self, index):
        x = self.data[index]
        y = self.targets[index]

        if self.transform:
            x = self.transform(x)

        return x.float(), y

    def __len__(self):
        return len(self.data)


def mnist():
    # FIX 6: replace hard-coded absolute Windows paths with a portable relative
    # path anchored to this file's location, so the code runs on any machine
    _HERE = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(_HERE, "data", "raw", "corruptmnist")

    # Define a transform to normalize the data
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )

    train_paths = [
        os.path.join(data_dir, f"train_{i}.npz")
        for i in range(5)
    ]

    X_train = np.concatenate(
        [np.load(train_file)["images"] for train_file in train_paths]
    )
    Y_train = np.concatenate(
        [np.load(train_file)["labels"] for train_file in train_paths]
    )

    X_test = np.load(os.path.join(data_dir, "test.npz"))["images"]
    Y_test = np.load(os.path.join(data_dir, "test.npz"))["labels"]

    train = MNISTdata(X_train, Y_train, transform=transform)
    # FIX 5: add num_workers for parallel CPU pre-fetching and pin_memory for
    # faster host-to-device transfers when a GPU is available
    trainloader = DataLoader(
        train, batch_size=64, shuffle=True, num_workers=2, pin_memory=True
    )

    test = MNISTdata(X_test, Y_test, transform=transform)
    testloader = DataLoader(
        test, batch_size=64, shuffle=False, num_workers=2, pin_memory=True
    )

    return trainloader, testloader
