# Import custom dataset loader
from stage_1_code.Dataset_Loader import Dataset_Loader

# Import PyTorch libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Import evaluation metrics
from sklearn.metrics import precision_score, recall_score, f1_score

# Import plotting library
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

# Load training data from CSV file
train_loader_obj = Dataset_Loader()
train_loader_obj.dataset_source_folder_path = "stage_2_data/"
train_loader_obj.dataset_source_file_name = "train.csv"
train_data = train_loader_obj.load()

# Load testing data from CSV file
test_loader_obj = Dataset_Loader()
test_loader_obj.dataset_source_folder_path = "stage_2_data/"
test_loader_obj.dataset_source_file_name = "test.csv"
test_data = test_loader_obj.load()

# Print number of training and testing samples
print("Training data:", len(train_data["X"]), len(train_data["y"]))
print("Testing data:", len(test_data["X"]), len(test_data["y"]))


# Convert training data into PyTorch tensors
X_train = torch.tensor(train_data["X"], dtype=torch.float32)
y_train = torch.tensor(train_data["y"], dtype=torch.long)

# Convert testing data into PyTorch tensors
X_test = torch.tensor(test_data["X"], dtype=torch.float32)
y_test = torch.tensor(test_data["y"], dtype=torch.long)

# Normalize pixel values from range 0-255 to 0-1
X_train = X_train / 255.0
X_test = X_test / 255.0

# Print tensor shapes
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# Create dataset and mini-batches for training
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)


# Define Convolutional Neural Network
class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Convolutional layers for feature extraction
        self.conv_layers = nn.Sequential(

            # First convolution layer
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Second convolution layer
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Fully connected layers for classification
        self.fc_layers = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):

        # Reshape flattened images into 28x28 grayscale images
        x = x.view(-1, 1, 28, 28)

        # Pass images through convolutional layers
        x = self.conv_layers(x)

        # Flatten feature maps before fully connected layers
        x = x.view(x.size(0), -1)

        # Pass flattened features through fully connected layers
        x = self.fc_layers(x)

        return x


# Initialize CNN model
model = CNN()

# Print model architecture
print(model)


# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# Number of training epochs
epochs = 15

# Store training loss values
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

    # Compute average epoch loss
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
precision = precision_score(y_test_np, predicted_np, average="weighted")

# Compute recall score
recall = recall_score(y_test_np, predicted_np, average="weighted")

# Compute F1 score
f1 = f1_score(y_test_np, predicted_np, average="weighted")

# Print evaluation metrics
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)


# Plot training loss curve
plt.plot(range(1, epochs + 1), losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")

# Save graph as image
plt.savefig("mnist_loss.png")