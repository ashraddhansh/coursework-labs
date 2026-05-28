import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

# Load data
(X_train, _), (X_test, _) = mnist.load_data()

# Normalize and flatten
X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 784).astype("float32") / 255.0

# --- Encoder ---
input_img = layers.Input(shape=(784,))

encoded = layers.Dense(128, activation='relu')(input_img)
encoded = layers.Dense(64, activation='relu')(encoded)
latent  = layers.Dense(32, activation='relu')(encoded)   # bottleneck

# --- Decoder ---
decoded = layers.Dense(64, activation='relu')(latent)
decoded = layers.Dense(128, activation='relu')(decoded)
output  = layers.Dense(784, activation='sigmoid')(decoded)

# Build model
autoencoder = models.Model(input_img, output)

# Compile
autoencoder.compile(
    optimizer='adam',
    loss='binary_crossentropy'
)

# Train
history = autoencoder.fit(
    X_train, X_train,   # input = output
    epochs=10,
    batch_size=256,
    validation_data=(X_test, X_test)
)

encoder = models.Model(input_img, latent)

compressed = encoder.predict(X_test[:5])
print("Compressed shape:", compressed.shape)

reconstructed = autoencoder.predict(X_test[:5])


n = 5
plt.figure(figsize=(10, 4))

for i in range(n):
    # Original
    plt.subplot(2, n, i+1)
    plt.imshow(X_test[i].reshape(28,28), cmap='gray')
    plt.axis('off')

    # Reconstructed
    plt.subplot(2, n, i+1+n)
    plt.imshow(reconstructed[i].reshape(28,28), cmap='gray')
    plt.axis('off')

plt.savefig("autoencoder_results_q08.png", dpi=300, bbox_inches='tight')
plt.close()
