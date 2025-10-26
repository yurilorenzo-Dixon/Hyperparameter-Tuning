# Hyperparameter Tuning for KNN - Iris Dataset

# Step 1: Import libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load the dataset
iris = load_iris()
X = iris.data
y = iris.target

# Step 3: Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 4: Evaluate different k values
k_values = range(1, 21)
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

# Step 5: Find the best k
best_k = k_values[np.argmax(accuracies)]
best_acc = max(accuracies)

print(f"Optimal K value: {best_k}")
print(f"Accuracy at K={best_k}: {best_acc:.4f}")

# Step 6: Plot results
plt.plot(k_values, accuracies, marker='o')
plt.title('KNN Hyperparameter Tuning - Iris Dataset')
plt.xlabel('K Value')
plt.ylabel('Accuracy')
plt.grid(True)
plt.show()
