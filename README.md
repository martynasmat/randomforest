# A simplified implementation of Decision Tree (CART) and Random Forest machine learning algorithms for classification for educational purposes.

## Decision Tree

### Implementation

The algorithm used in the implementation is CART (classification and regression tree).
Splits are evaluated using Gini impurity. The split with the lowest weighted Gini impurity is chosen:
`(left_count * gini_left) + (right_count * gini_right)`.
Candidate splits are evaluated using mid-points between sorted distinct observations for the thresholds.

### Stopping criteria:

- All remaining observations are of the same class
- All feature values are constant within a node (class with the most observations is assigned to the leaf node in this case, or randomly in case of a tie - `self.random_state`)

### Limitations:

- No configurable hyperparameters
- No pre-pruning or post-pruning
- No regression
- Only numerical features