import torch, torch.nn as nn 
from model import build_model
from data import test_loader, calib_loader      # calib_loader = train images, no augmentation

model = build_model()
model.load_state_dict(torch.load("baseline.pt"))
model.eval()
loss_fn = nn.CrossEntropyLoss()     # plain loss, no label smoothing, for reporting

def stats(loader):
    correct, loss_sum = 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            out = model(images)
            loss_sum += loss_fn(out, labels).item() * images.size(0)
            correct += (out.argmax(1) == labels).sum().item()
    n = len(loader.dataset)
    return correct / n * 100, loss_sum / n


print("train acc/loss:", stats(calib_loader))
print("test  acc/loss:", stats(test_loader))
