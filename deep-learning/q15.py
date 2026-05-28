import tensorflow as tf
from tensorflow.keras.datasets import cifar10

# Load CIFAR-10
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Normalize (important)
X_train = X_train / 255.0
X_test = X_test / 255.0

from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    # Convolution Block 1
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    # Convolution Block 2
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    # Convolution Block 3
    layers.Conv2D(128, (3,3), activation='relu'),

    # Flatten + Dense
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')  # 10 classes
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2
)

loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

import numpy as np

preds = model.predict(X_test[:5])
classes = np.argmax(preds, axis=1)

print("Predicted:", classes)
print("Actual:   ", y_test[:5].flatten())

import matplotlib.pyplot as plt

# Accuracy
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(['Train','Validation'])
plt.title('Accuracy')
plt.savefig("cnn_accuracy_q15.png", dpi=300, bbox_inches='tight')
plt.close()

# Loss
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['Train','Validation'])
plt.title('Loss')
plt.savefig("cnn_loss_q15.png", dpi=300, bbox_inches='tight')
plt.close()

