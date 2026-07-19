from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression
lr = LogisticRegression(max_iter=200)
lr.fit(X_train, y_train)

pred1 = lr.predict(X_test)

print("Logistic Regression Accuracy:")
print(accuracy_score(y_test, pred1))

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)

pred2 = rf.predict(X_test)

print("Random Forest Accuracy:")
print(accuracy_score(y_test, pred2))

print("\nClassification Report:")
print(classification_report(y_test, pred2))
from sklearn.model_selection import cross_val_score

scores = cross_val_score(rf, X, y, cv=5)

print("Cross Validation Scores:", scores)
print("Average CV Score:", scores.mean())
import matplotlib.pyplot as plt

plt.scatter(
    iris.data[:,0],
    iris.data[:,1],
    c=iris.target
)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Iris Flower Classification")
plt.show()