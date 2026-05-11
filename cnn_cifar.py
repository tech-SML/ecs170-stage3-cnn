# Import required libraries
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Import evaluation metrics
from sklearn.metrics import precision_score, recall_score, f1_score

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

# Load CIFAR dataset
f = open("stage_3_data/CIFAR", "rb")
data = pickle.load(f)
f.close()


# Extract training images and labels
X_train = [instance["image"] for instance in data["train"]]
y_train = [instance["label"] for instance in data["train"]]

# Extract testing images and labels
X_test = [instance["image"] for instance in data["test"]]
y_test = [instance["label"] for instance in data["test"]]


# Convert lists into NumPy arrays
X_train = np.array(X_train)
X_test = np.array(X_test)

y_train = np.array(y_train)
y_test = np.array(y_test)


# Convert NumPy arrays into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# Normalize pixel values from 0-255 to 0-1
X_train = X_train / 255.0
X_test = X_test / 255.0


# Change image format from:
# [batch_size, height, width, channels]
# to PyTorch CNN format:
# [batch_size, channels, height, width]
X_train = X_train.permute(0, 3, 1, 2)
X_test = X_test.permute(0, 3, 1, 2)


# Print tensor shapes
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# Create mini-batches for training
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)


# Define CNN model for CIFAR object classification
class CIFARCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Convolutional layers for extracting image features
        self.conv_layers = nn.Sequential(

            # First convolution layer
            # Input has 3 channels because CIFAR images are RGB
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Second convolution layer
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Fully connected layers for final classification
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):

        # Pass images through convolutional layers
        x = self.conv_layers(x)

        # Flatten feature maps before fully connected layers
        x = x.reshape(x.size(0), -1)

        # Pass flattened features through classification layers
        x = self.fc_layers(x)

        return x


# Initialize CNN model
model = CIFARCNN()

# Print model architecture
print(model)


# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# Number of training epochs
epochs = 15

# Store loss values
losses = []


# Training loop
for epoch in range(epochs):

    total_loss = 0

    # Iterate through mini-batches
    for batch_X, batch_y in train_loader:

        # Forward pass
        outputs = model(batch_X)

        # Compute loss
        loss = criterion(outputs, batch_y)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        # Add batch loss to total loss
        total_loss += loss.item()

    # Compute average loss for the epoch
    avg_loss = total_loss / len(train_loader)

    # Save loss value
    losses.append(avg_loss)

    # Print training progress
    print(f"Epoch {epoch + 1}, Loss: {avg_loss}")


# Evaluate model on testing data
with torch.no_grad():

    # Forward pass on testing data
    outputs = model(X_test)

    # Get predicted class labels
    _, predicted = torch.max(outputs, 1)

    # Compute testing accuracy
    accuracy = (predicted == y_test).float().mean()

# Print testing accuracy
print("Test Accuracy:", accuracy.item())


# Convert tensors into NumPy arrays for sklearn metrics
predicted_np = predicted.numpy()
y_test_np = y_test.numpy()

# Compute precision score
precision = precision_score(
    y_test_np,
    predicted_np,
    average="weighted",
    zero_division=0
)

# Compute recall score
recall = recall_score(
    y_test_np,
    predicted_np,
    average="weighted",
    zero_division=0
)

# Compute F1 score
f1 = f1_score(
    y_test_np,
    predicted_np,
    average="weighted",
    zero_division=0
)

# Print evaluation metrics
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

# Plot training loss curve
plt.plot(range(1, epochs + 1), losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CIFAR Training Loss Curve")

# Save graph as image
plt.savefig("cifar_loss.png")