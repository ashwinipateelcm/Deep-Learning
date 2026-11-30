import torch, torch.nn as nn
import argparse
from torchvision import transforms, datasets, models

torch.manual_seed(0)
mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)
#1. Data
train_transform = transforms.Compose([
                                    transforms.RandomCrop(32, padding=4),
                                    transforms.RandomHorizontalFlip(),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean, std)
                                    ])
test_transform = transforms.Compose([
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean, std)
                                    ])

train_dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=train_transform)
test_dataset = datasets.CIFAR10(root="data", train=False, download=True, transform=test_transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=500, shuffle=False)


#2. Model
model = models.mobilenet_v2(num_classes=10)
model.features[0][0].stride = (1, 1)   # 32x32 images need stride 1 in the first layer

#3. Loss + Optimizer
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

decay = [p for p in model.parameters() if p.dim() > 1]
no_decay = [p for p in model.parameters() if p.dim() <= 1]
optimizer = torch.optim.SGD(
    [{"params": decay, "weight_decay": 4e-5},
     {"params": no_decay, "weight_decay": 0}],
    lr=0.1, momentum=0.9, nesterov=True)

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=30)
args = parser.parse_args()
EPOCHS = args.epochs
scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=0.1, epochs=EPOCHS, steps_per_epoch=len(train_loader))



#4.Evaluate
def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
    return correct / len(loader.dataset) * 100




#5.Train loop
for epoch in range(EPOCHS):
    model.train()
    for images, labels in train_loader:
        out = model(images)
        loss = loss_fn(out, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    print(epoch + 1, loss.item(), evaluate(model, test_loader))

torch.save(model.state_dict(), "baseline.pt")   # save the trained weights



