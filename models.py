"""Networks and data: the tanh MLP used as the PINN, and the MLP classifiers with
their CIFAR-10 and MNIST loaders."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import datasets, transforms

CIFAR_MEAN, CIFAR_STD = (.4914, .4822, .4465), (.247, .243, .261)
GRAY_MEAN, GRAY_STD = (.4809,), (.2392,)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim=1, width=10, depth=3, activation=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_dim, width), activation()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), activation()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PINN(MLP):
    pass


def cifar10_transform(size=8, gray=True):
    ops = []
    if gray:
        ops.append(transforms.Grayscale(1))
    if size != 32:
        ops.append(transforms.Resize([size, size]))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(GRAY_MEAN if gray else CIFAR_MEAN,
                             GRAY_STD if gray else CIFAR_STD),
    ]
    return transforms.Compose(ops), (1 if gray else 3) * size * size


class CIFAR10MLP(MLP):
    def __init__(self, width=20, depth=3, size=8, gray=True, activation=nn.ReLU):
        super().__init__(cifar10_transform(size, gray)[1], 10, width, depth,
                         activation)

    def forward(self, x):
        return super().forward(x.flatten(1))


def make_cifar10_loaders(root='./data', n_train=5000, batch_size=128, workers=2,
                         size=8, gray=True):
    tf, _ = cifar10_transform(size, gray)

    train = datasets.CIFAR10(root, train=True, download=True, transform=tf)
    test = datasets.CIFAR10(root, train=False, download=True, transform=tf)

    return (
        torch.utils.data.DataLoader(
            torch.utils.data.Subset(train, range(n_train)),
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
        ),
        torch.utils.data.DataLoader(test, batch_size=batch_size, num_workers=workers),
    )


MNIST_MEAN, MNIST_STD = (.1307,), (.3081,)


def mnist_transform(size=28):
    ops = []
    if size != 28:
        ops.append(transforms.Resize([size, size]))
    ops += [transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)]
    return transforms.Compose(ops), size * size


class MNISTMLP(MLP):
    def __init__(self, width=200, depth=2, size=28, activation=nn.Tanh):
        super().__init__(mnist_transform(size)[1], 10, width, depth, activation)

    def forward(self, x):
        return super().forward(x.flatten(1))


def make_mnist_loaders(root='./data', n_train=5000, batch_size=50, workers=2,
                       size=28):
    tf, _ = mnist_transform(size)

    train = datasets.MNIST(root, train=True, download=True, transform=tf)
    test = datasets.MNIST(root, train=False, download=True, transform=tf)

    return (
        torch.utils.data.DataLoader(
            torch.utils.data.Subset(train, range(n_train)),
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
        ),
        torch.utils.data.DataLoader(test, batch_size=batch_size, num_workers=workers),
    )
