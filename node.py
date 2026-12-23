class Node:
    def __init__(
            self,
            left = None,
            right = None,
            test_feature: str = None,
            test_value: float = None,
            classify_as: str = None,
    ):
        self.left = left
        self.right = right
        self.test_feature = test_feature
        self.test_value = test_value
        self.classify_as = classify_as