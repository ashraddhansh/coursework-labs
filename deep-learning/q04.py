import numpy as np
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

# Load dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize and reshape
X_train = X_train.reshape(-1, 784) / 255.0
X_test = X_test.reshape(-1, 784) / 255.0

# One-hot encoding
def one_hot(y, num_classes=10):
    return np.eye(num_classes)[y]

y_train_oh = one_hot(y_train)
y_test_oh = one_hot(y_test)

# Activation functions
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

# Loss
def cross_entropy(y_true, y_pred):
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-9), axis=1))

# Initialize weights
np.random.seed(42)

W1 = np.random.randn(784, 128) * 0.01
b1 = np.zeros((1, 128))

W2 = np.random.randn(128, 64) * 0.01
b2 = np.zeros((1, 64))

W3 = np.random.randn(64, 10) * 0.01
b3 = np.zeros((1, 10))

# Training parameters
lr = 0.01
epochs = 10
batch_size = 64

# Training loop (Backpropagation)
for epoch in range(epochs):
    for i in range(0, len(X_train), batch_size):
        X_batch = X_train[i:i+batch_size]
        y_batch = y_train_oh[i:i+batch_size]

        # Forward pass
        z1 = X_batch @ W1 + b1
        a1 = relu(z1)

        z2 = a1 @ W2 + b2
        a2 = relu(z2)

        z3 = a2 @ W3 + b3
        a3 = softmax(z3)

        # Loss
        loss = cross_entropy(y_batch, a3)

        # Backpropagation
        dz3 = a3 - y_batch
        dW3 = a2.T @ dz3
        db3 = np.sum(dz3, axis=0, keepdims=True)

        dz2 = (dz3 @ W3.T) * relu_derivative(z2)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        dz1 = (dz2 @ W2.T) * relu_derivative(z1)
        dW1 = X_batch.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Update
        W3 -= lr * dW3
        b3 -= lr * db3
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

# Prediction
def predict(X):
    a1 = relu(X @ W1 + b1)
    a2 = relu(a1 @ W2 + b2)
    a3 = softmax(a2 @ W3 + b3)
    return np.argmax(a3, axis=1)

# Evaluate
preds = predict(X_test)
accuracy = np.mean(preds == y_test)

print("Test Accuracy:", accuracy)


# Select random test samples
num_samples = 10
indices = np.random.choice(len(X_test), num_samples, replace=False)

# Get predictions
predictions = predict(X_test)

# Plot images
plt.figure(figsize=(12, 5))

for i, idx in enumerate(indices):
    plt.subplot(2, 5, i + 1)
    
    image = X_test[idx].reshape(28, 28)
    true_label = y_test[idx]
    pred_label = predictions[idx]
    
    plt.imshow(image, cmap='gray')
    plt.title(f"T:{true_label} P:{pred_label}",
              color='green' if true_label == pred_label else 'red')
    plt.axis('off')

plt.tight_layout()
plt.savefig("digit_recogni_q04.png", dpi=300, bbox_inches='tight')
