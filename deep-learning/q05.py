import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np

# Load dataset
iris = load_iris()
X = iris.data        # shape (150, 4)
y = iris.target      # 0,1,2

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build model
model = Sequential([
    Input(shape=(4,)),
    Dense(8, activation='relu'),
    Dense(6, activation='relu'),
    Dense(3, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(X_train, y_train, epochs=50, batch_size=5, verbose=1)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

print("--Predictions for 5 test samples--")
# Predict
predictions = model.predict(X_test[:5])
predicted_classes = np.argmax(predictions, axis=1)

print("\nPredictions (probabilities):\n", predictions)
print("Predicted classes:", predicted_classes)
print("Actual classes:   ", y_test[:5])
