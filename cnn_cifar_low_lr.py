import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score


# Load CIFAR dataset
f = open("stage_3_data/CIFAR", "rb")
data = pickle.load(f)
f.close()


# Extract training data
X_train = [instance["image"] for instance in data["train"]]
y_train = [instance["label"] for instance in data["train"]]

# Extract testing data
X_test = [instance["image"] for instance in data["test"]]
y_test = [instance["label"] for instance in data["test"]]


# Convert to numpy arrays
X_train = np.array(X_train)
X_test = np.array(X_test)

y_train = np.array(y_train)
y_test = np.array(y_test)


# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0


# Change shape from:
# [batch, 32, 32, 3]
# to:
# [batch, 3, 32, 32]
X_train = X_train.permute(0, 3, 1, 2)
X_test = X_test.permute(0, 3, 1, 2)


print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# DataLoader
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)


# CNN model
class CIFARCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc_layers(x)
        return x


model = CIFARCNN()
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)


epochs = 15
losses = []

for epoch in range(epochs):
    total_loss = 0

    for batch_X, batch_y in train_loader:
        outputs = model(batch_X)

        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    losses.append(avg_loss)

    print(f"Epoch {epoch + 1}, Loss: {avg_loss}")


# Evaluate model
with torch.no_grad():
    outputs = model(X_test)

    _, predicted = torch.max(outputs, 1)

    accuracy = (predicted == y_test).float().mean()

print("Test Accuracy:", accuracy.item())


# Metrics
predicted_np = predicted.numpy()
y_test_np = y_test.numpy()

precision = precision_score(
    y_test_np,
    predicted_np,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test_np,
    predicted_np,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test_np,
    predicted_np,
    average="weighted",
    zero_division=0
)

print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)