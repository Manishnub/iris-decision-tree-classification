
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Data load aur check
iris = load_iris(as_frame=True)
df = iris.frame
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
features = iris.feature_names
X, y = df[features], df["species"]

print(df.head())
print("\nMissing values:")
print(df.isnull().sum())
print("\nAverage:", np.round(X.mean().to_numpy(), 2))

# 2. Graph
for name, group in df.groupby("species"):
    plt.scatter(group["petal length (cm)"], group["petal width (cm)"], label=name)
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.legend()
plt.show()

# 3. Decision Tree (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, pred) * 100:.2f}%")
print(classification_report(y_test, pred))

plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=features,
          class_names=list(model.classes_), filled=True)
plt.show()