from node import Node
import pandas as pd
import random
import numpy as np
import math

class DecisionTreeRF:
    def __init__(
            self,
            data: pd.DataFrame,
            target: pd.Series,
            random_state: np.random.RandomState
    ):
        self.root = Node(None, None, None, None, None)
        self.data = data
        self.target = target
        self.random_state = random_state

    @staticmethod
    def calculate_set_gini(
            t: pd.Series,
            set_size: int
    ) -> float:
        gini = 0
        for cls in t.unique():
            gini += pow(t[t == cls].count() / set_size, 2)
        return 1 - gini

    def calculate_split_gini(
            self,
            target_left: pd.Series,
            target_right: pd.Series
    ) -> float:
        left_count = target_left.count()
        right_count = target_right.count()

        gini_left = self.calculate_set_gini(target_left, left_count)
        gini_right = self.calculate_set_gini(target_right, right_count)

        return (left_count * gini_left) + (right_count * gini_right)

    def bootstrap(self) -> None:
        self.data = self.data.sample(frac=1, random_state=self.random_state, replace=True)
        self.target = self.target.loc[self.data.index]
        self.data = self.data.reset_index(drop=True)
        self.target = self.target.reset_index(drop=True)

    def train(self) -> None:
        self.bootstrap()
        self.root = self.train_loop(self.target, self.data)
        return

    def train_loop(self, target: pd.Series, data: pd.DataFrame) -> Node:
        n_unique = data.nunique()
        splittable = data.columns[n_unique > 1]

        if target.nunique() == 1 or len(splittable) == 0:
            return Node(classify_as=self.random_state.choice(target.mode()))

        n_features = min(int(math.sqrt(len(data.columns))), len(splittable))
        random_features = self.random_state.choice(splittable, n_features, replace=False)

        min_gini = float("inf")
        for feature in random_features:
            candidate = data[feature].drop_duplicates().sort_values()
            candidate = (candidate + candidate.shift(-1)) / 2
            candidate = candidate.dropna()

            for value in candidate:
                split_left, split_right = data[data[feature] <= value], data[data[feature] > value]
                gini = self.calculate_split_gini(target[split_left.index], target[split_right.index])
                if gini < min_gini:
                    min_gini = gini
                    best_feature = feature
                    best_value = value
                    best_split_left = split_left
                    best_split_right = split_right

        curr = Node(
            None,
            None,
            best_feature,
            best_value,
            None,
        )
        curr.left = self.train_loop(target[data[best_feature] <= best_value], best_split_left)
        curr.right = self.train_loop(target[data[best_feature] > best_value], best_split_right)

        return curr

    def classify(self, data: pd.DataFrame) -> pd.Series:
        return self.classify_loop(self.root, data)

    def classify_loop(self, node: Node, data: pd.DataFrame) -> pd.Series:
        if node.classify_as is not None:
            return pd.Series(node.classify_as, index=data.index)

        pred_left = self.classify_loop(node.left, data[data[node.test_feature] <= node.test_value])
        pred_right = self.classify_loop(node.right, data[data[node.test_feature] > node.test_value])
        return pd.concat([pred_left, pred_right]).reindex(data.index)