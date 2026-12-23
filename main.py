import pandas as pd
from decision_tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier as sklearn_tree


X, y = datasets.load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=100)
classifier = DecisionTreeClassifier(X_train, y_train)
classifier.train()
classifier.classify(X_test)

predictions = classifier.classify(X_test)
print(accuracy_score(y_test, predictions))

sklearn_classifier = sklearn_tree()
sklearn_classifier.fit(X_train, y_train)
sklearn_predictions = sklearn_classifier.predict(X_test)
print(accuracy_score(y_test, sklearn_predictions))