from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Step 1: Sample documents
documents = [
    "The team won the football match",
    "The player scored a goal",
    "Football is a popular sport",
    "The government passed a new law",
    "Elections will be held next year",
    "The president gave a speech",
]

# Labels: 0 = Sports, 1 = Politics
labels = [0, 0, 0, 1, 1, 1]

# Step 2: Convert text into numeric features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(documents)

# Step 3: Split dataset into train/test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.3, random_state=42
)

# Step 4: Train Naïve Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 5: Predict on the test set
predictions = model.predict(X_test)

print("Predictions on Test Documents:")
for doc, pred, actual in zip(
    [documents[i] for i in range(len(documents)) if i in X_test.nonzero()[0]],
    predictions,
    y_test
):
    print(f"Document: {doc}")
    print(f"Predicted class: {'Sports' if pred == 0 else 'Politics'}")
    print(f"Actual class: {'Sports' if actual == 0 else 'Politics'}\n")

# Step 6: Classify new unseen documents
new_docs = [
    "The player was elected as captain",
    "The minister visited the city",
]

new_X = vectorizer.transform(new_docs)
new_preds = model.predict(new_X)

print("\nNew Document Predictions:")
for doc, pred in zip(new_docs, new_preds):
    print(f"Document: {doc}")
    print(f"Predicted class: {'Sports' if pred == 0 else 'Politics'}")
