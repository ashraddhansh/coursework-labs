import pandas as pd
import numpy as np

# Load CSV
df = pd.read_csv("placement.csv")

# Features and Labels
X = df[['cgpa', 'resume_score']].values
y = df['placed'].values

# Convert labels 0 -> -1
y = df['placed'].astype(int).to_numpy()
y = np.where(y == 0, -1, 1)

class Perceptron:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        self.weights = np.zeros(X.shape[1])
        self.bias = 0

        for _ in range(self.epochs):
            for i in range(len(X)):
                linear_output = np.dot(X[i], self.weights) + self.bias
                y_pred = 1 if linear_output >= 0 else -1

                if y_pred != y[i]:
                    self.weights += self.lr * y[i] * X[i]
                    self.bias += self.lr * y[i]

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output >= 0, 1, -1)

# Train Model
model = Perceptron(lr=0.01, epochs=1000)
model.fit(X, y)

print("Weights:", model.weights)
print("Bias:", model.bias)

# Predict on training data
preds = model.predict(X)
print("Predictions:", preds)

# Accuracy
accuracy = np.mean(preds == y)
print("Accuracy:", accuracy)
