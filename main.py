import pandas as pd
from decision_tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier as sklearn_tree
from random_forest import RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier as sklearn_rf


# My implementation (Decision Tree)
X, y = datasets.load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
dt_classifier = DecisionTreeClassifier(X_train, y_train)
dt_classifier.train()

predictions = dt_classifier.classify(X_test)
print("DECISION TREE - MY IMPLEMENTATION")
print(accuracy_score(y_test, predictions))

# My implementation (Random Forest)
rf_classifier = RandomForestClassifier(X_train, y_train, 10, 42)
rf_classifier.train()
print("RANDOM FOREST - MY IMPLEMENTATION")
print(accuracy_score(y_test, rf_classifier.classify(X_test)))

# Sklearn implementation (Decision Tree)
sklearn_dt = sklearn_tree()
sklearn_dt.fit(X_train, y_train)
predictions = pd.DataFrame(sklearn_dt.predict(X_test))
print("DECISION TREE - SKLEARN")
print(accuracy_score(y_test, predictions))

# Sklearn implementation
sklearn_rf = sklearn_rf(n_estimators=10, random_state=42)
sklearn_rf.fit(X_train, y_train)
predictions = pd.DataFrame(sklearn_rf.predict(X_test))
print("RANDOM FOREST - SKLEARN")
print(accuracy_score(y_test, predictions))