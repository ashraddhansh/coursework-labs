import tensorflow as tf
from tensorflow.keras import layers
import numpy as np

class SimpleDNC(tf.keras.Model):
    def __init__(self, memory_size=10, word_size=8, controller_units=32):
        super(SimpleDNC, self).__init__()

        self.memory_size = memory_size
        self.word_size = word_size
        self.controller_units = controller_units

        # Controller
        self.controller = layers.LSTM(controller_units, return_sequences=True)

        # Generate read/write weights
        self.read_dense = layers.Dense(memory_size)
        self.write_dense = layers.Dense(memory_size)

        # Write vector
        self.write_vector = layers.Dense(word_size)

        # Output layer
        self.output_layer = layers.Dense(word_size)

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        time_steps = tf.shape(inputs)[1]

        # Initialize memory
        memory = tf.zeros((batch_size, self.memory_size, self.word_size))

        # Controller output
        controller_output = self.controller(inputs)  # (B, T, 32)

        outputs = []

        for t in range(inputs.shape[1]):
            ctrl_t = controller_output[:, t, :]  # (B, 32)

            # -------- READ --------
            read_weights = tf.nn.softmax(self.read_dense(ctrl_t))  # (B, 10)

            read_weights_exp = tf.expand_dims(read_weights, -1)  # (B, 10, 1)
            read_vector = tf.reduce_sum(read_weights_exp * memory, axis=1)  # (B, 8)

            # -------- WRITE --------
            write_weights = tf.nn.softmax(self.write_dense(ctrl_t))  # (B, 10)
            write_weights_exp = tf.expand_dims(write_weights, -1)  # (B, 10, 1)

            write_vec = self.write_vector(ctrl_t)  # (B, 8)
            write_vec_exp = tf.expand_dims(write_vec, 1)  # (B, 1, 8)

            memory += write_weights_exp * write_vec_exp  # (B, 10, 8)

            # -------- OUTPUT --------
            combined = tf.concat([ctrl_t, read_vector], axis=-1)
            out = self.output_layer(combined)

            outputs.append(out)

        outputs = tf.stack(outputs, axis=1)  # (B, T, 8)
        return outputs


# ---------------------------
# Dummy Data (Copy Task)
# ---------------------------
def generate_data(batch_size=32, seq_len=5, feature_size=8):
    X = np.random.rand(batch_size, seq_len, feature_size)
    y = X.copy()
    return X, y


# ---------------------------
# Train
# ---------------------------
model = SimpleDNC()

model.compile(optimizer='adam', loss='mse')

for epoch in range(20):
    X, y = generate_data()
    loss = model.train_on_batch(X, y)
    print(f"Epoch {epoch}, Loss: {loss:.4f}")


# ---------------------------
# Test
# ---------------------------
X_test, y_test = generate_data(batch_size=1)

pred = model.predict(X_test)

print("\nInput:\n", X_test)
print("\nOutput:\n", pred)
