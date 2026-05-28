import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Dataset
data = [
    ("hi", "salut"),
    ("hello", "bonjour"),
    ("how are you", "comment ca va"),
    ("i am fine", "je vais bien"),
    ("thank you", "merci"),
    ("good night", "bonne nuit"),
    ("see you", "a bientot"),
]

input_texts = [x[0] for x in data]
target_texts = ["start " + x[1] + " end" for x in data]

# Tokenization
input_tokenizer = Tokenizer()
target_tokenizer = Tokenizer()

input_tokenizer.fit_on_texts(input_texts)
target_tokenizer.fit_on_texts(target_texts)

encoder_input = input_tokenizer.texts_to_sequences(input_texts)
decoder_input = target_tokenizer.texts_to_sequences(target_texts)

max_len_enc = max(len(x) for x in encoder_input)
max_len_dec = max(len(x) for x in decoder_input)

encoder_input = pad_sequences(encoder_input, maxlen=max_len_enc, padding='post')
decoder_input = pad_sequences(decoder_input, maxlen=max_len_dec, padding='post')

# Decoder target (shifted)
decoder_target = np.zeros_like(decoder_input)
decoder_target[:, :-1] = decoder_input[:, 1:]

# Expand dims for sparse loss
decoder_target = np.expand_dims(decoder_target, -1)

# Build Model
latent_dim = 64

# Encoder
encoder_inputs = layers.Input(shape=(None,))
encoder_embedding = layers.Embedding(len(input_tokenizer.word_index)+1, 64)
enc_emb = encoder_embedding(encoder_inputs)

encoder_lstm = layers.LSTM(latent_dim, return_state=True)
_, state_h, state_c = encoder_lstm(enc_emb)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = layers.Input(shape=(None,))
decoder_embedding = layers.Embedding(len(target_tokenizer.word_index)+1, 64)
dec_emb = decoder_embedding(decoder_inputs)

decoder_lstm = layers.LSTM(latent_dim, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)

decoder_dense = layers.Dense(len(target_tokenizer.word_index)+1, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Training model
model = models.Model([encoder_inputs, decoder_inputs], decoder_outputs)

# Compile & Train
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy'
)

model.fit(
    [encoder_input, decoder_input],
    decoder_target,
    epochs=300,
    verbose=0
)

# Inference Models

# Encoder model
encoder_model = models.Model(encoder_inputs, encoder_states)

# Decoder setup
decoder_state_input_h = layers.Input(shape=(latent_dim,))
decoder_state_input_c = layers.Input(shape=(latent_dim,))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

dec_emb2 = decoder_embedding(decoder_inputs)

decoder_outputs2, state_h2, state_c2 = decoder_lstm(
    dec_emb2, initial_state=decoder_states_inputs
)

decoder_states2 = [state_h2, state_c2]
decoder_outputs2 = decoder_dense(decoder_outputs2)

decoder_model = models.Model(
    [decoder_inputs] + decoder_states_inputs,
    [decoder_outputs2] + decoder_states2
)

# Reverse lookup
reverse_target_index = {i: w for w, i in target_tokenizer.word_index.items()}

# Decode Function
def decode_sequence(input_seq):
    states_value = encoder_model.predict(input_seq, verbose=0)

    target_seq = np.array([[target_tokenizer.word_index['start']]])

    decoded_sentence = ""

    while True:
        output_tokens, h, c = decoder_model.predict(
            [target_seq] + states_value,
            verbose=0
        )

        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = reverse_target_index.get(sampled_token_index, "")

        if sampled_word == "end" or len(decoded_sentence.split()) > 10:
            break

        decoded_sentence += " " + sampled_word

        target_seq = np.array([[sampled_token_index]])
        states_value = [h, c]

    return decoded_sentence.strip()

# Test
test_sentence = "i am fine"
seq = input_tokenizer.texts_to_sequences([test_sentence])
seq = pad_sequences(seq, maxlen=max_len_enc)

print("Input:", test_sentence)
print("Output:", decode_sequence(seq))
