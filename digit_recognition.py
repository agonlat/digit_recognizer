import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Optional: Auto GPU support
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# MNIST transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Dataset & DataLoader
train_data = datasets.MNIST(root="data", train=True, transform=transform, download=True)
test_data = datasets.MNIST(root="data", train=False, transform=transform, download=True)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)

# Neural Network
class FFNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.layers(x)

ffnn = FFNN().to(device)

# Training function
def train(model, loader, optimizer, loss_fn):
    model.train()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss = loss_fn(preds, labels)
        loss.backward()
        optimizer.step()

# Testing function
def test(model, loader, loss_fn):
    model.eval()
    correct, total, test_loss = 0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images)

            test_loss += loss_fn(preds, labels).item()
            correct += (preds.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    print(f"Accuracy: {correct / total:.4f}, Loss: {test_loss / len(loader):.4f}")

# Loss & optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(ffnn.parameters(), lr=0.001)

# Training loop
for epoch in range(5):
    train(ffnn, train_loader, optimizer, loss_fn)
    print(f"Epoch {epoch + 1}:")
    test(ffnn, test_loader, loss_fn)

# Visualize one prediction
image, label = test_data[0]
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Actual: {label}")
plt.show()

ffnn.eval()
with torch.no_grad():
    pred = ffnn(image.unsqueeze(0).to(device))
    print("Predicted:", pred.argmax().item(), "| Actual:", label)
