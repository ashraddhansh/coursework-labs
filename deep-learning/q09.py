import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

df = pd.read_csv(
    "tweets.csv",
    encoding='latin-1',
    header=None
)

df.columns = ['label','id','date','query','user','text']

# Keep only needed columns
df = df[['text', 'label']]

# Convert labels: 0 → 0, 4 → 1
df['label'] = df['label'].map({0: 0, 4: 1})

# OPTIONAL: reduce size (recommended for testing)
df = df.sample(50000, random_state=42)



vocab_size = 10000
max_len = 50

tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(df['text'])

sequences = tokenizer.texts_to_sequences(df['text'])
padded = pad_sequences(sequences, maxlen=max_len, padding='post')


X_train, X_test, y_train, y_test = train_test_split(
    padded, df['label'].values,
    test_size=0.2,
    random_state=42
)


model = models.Sequential([
    layers.Input(shape=(max_len,)),
    
    layers.Embedding(vocab_size, 64),
    
    layers.GlobalAveragePooling1D(),
    
    layers.Dense(32, activation='relu'),
    
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)

loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

def predict_sentiment(text):
    seq = tokenizer.texts_to_sequences([text])
    padded_seq = pad_sequences(seq, maxlen=max_len)
    
    prob = model.predict(padded_seq)[0][0]
    
    print(text)
    print("Positive" if prob > 0.5 else "Negative", f"({prob:.2f})")

predict_sentiment("I love this phone!")
predict_sentiment("This is the worst experience ever")
