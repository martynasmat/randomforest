import pandas as pd
import random
import numpy as np
from decision_tree_rf import DecisionTreeRF


class RandomForestClassifier:
    def __init__(
            self,
            data: pd.DataFrame,
            target: pd.Series,
            n_trees: int = 100,
            random_state: int = 42,
    ):
        self.n_trees = n_trees
        self.data = data
        self.target = target
        self.seed = random_state
        self.random_state = np.random.RandomState(self.seed)
        self.trees = []

    def train(self) -> None:
        for i in range(self.n_trees):
            self.trees.append(DecisionTreeRF(self.data, self.target, random_state=self.random_state))

        for tree in self.trees:
            tree.train()

        return

    def classify(self, data: pd.DataFrame) -> pd.Series:
        predictions = [tree.classify(data) for tree in self.trees]
        return pd.concat(predictions, axis=1).mode(axis=1).apply(lambda row: self.random_state.choice(row.dropna()), axis=1)