from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Step 1: Load the Iris dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target
class_names = iris.target_names

# Step 2: Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 3: Create k-NN classifier
knn = KNeighborsClassifier(n_neighbors=3)

# Step 4: Train the model
knn.fit(X_train, y_train)

# Step 5: Predict on the test set
y_pred = knn.predict(X_test)

# Step 6: Print correct and wrong predictions
print("\nCorrect Predictions:")
for features, actual, pred in zip(X_test, y_test, y_pred):
    if actual == pred:
        print(f"Features={features} | Actual={class_names[actual]} | Predicted={class_names[pred]}")

print("\nWrong Predictions:")
for features, actual, pred in zip(X_test, y_test, y_pred):
    if actual != pred:
        print(f"Features={features} | Actual={class_names[actual]} | Predicted={class_names[pred]}")

# Step 7: Print accuracy
accuracy = knn.score(X_test, y_test)
print(f"\nAccuracy: {accuracy*100:.2f}%")
