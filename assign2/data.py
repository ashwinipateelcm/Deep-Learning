import torch
from torchvision import datasets, transforms

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

transform = transforms.Compose([
                            transforms.ToTensor(),
                            transforms.Normalize(mean, std)
                            ])

train_transform = transforms.Compose([
                            transforms.RandomCrop(32, padding=4),
                            transforms.RandomHorizontalFlip(),
                            transforms.ToTensor(),
                            transforms.Normalize(mean, std)
                            ])


train_dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=train_transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)

test_dataset = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=500, shuffle=False)

calib_dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
calib_loader = torch.utils.data.DataLoader(calib_dataset, batch_size=128, shuffle=True)


#print(len(train_dataset))

#4.Evaluate
def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
    return correct / len(loader.dataset) * 100

