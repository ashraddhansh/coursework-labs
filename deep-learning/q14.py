import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# ---------------------------
# 1. Load Dataset
# ---------------------------
vocab_size = 10000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

# Pad sequences
max_len = 200
X_train = pad_sequences(X_train, maxlen=max_len, padding='post')
X_test  = pad_sequences(X_test,  maxlen=max_len, padding='post')

# ---------------------------
# 2. Build Model
# ---------------------------
model = models.Sequential([
    layers.Input(shape=(max_len,)),

    layers.Embedding(vocab_size, 64),

    layers.LSTM(64),

    layers.Dense(32, activation='relu'),

    layers.Dense(1, activation='sigmoid')
])

# ---------------------------
# 3. Compile
# ---------------------------
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ---------------------------
# 4. Train
# ---------------------------
history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# ---------------------------
# 5. Evaluate
# ---------------------------
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# ---------------------------
# 6. Predictions
# ---------------------------
probs = model.predict(X_test)
preds = (probs > 0.5).astype(int)

print("\nClassification Report:\n", classification_report(y_test, preds))

# ---------------------------
# 7. Accuracy Curve
# ---------------------------
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])

plt.savefig("sentiment_accuracy.png", dpi=300, bbox_inches='tight')
plt.close()

# ---------------------------
# 8. Loss Curve
# ---------------------------
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])

plt.savefig("sentiment_loss.png", dpi=300, bbox_inches='tight')
plt.close()

# ---------------------------
# 9. Confusion Matrix
# ---------------------------
cm = confusion_matrix(y_test, preds)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("sentiment_confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()
