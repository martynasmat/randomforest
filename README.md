# A simplified implementation of Decision Tree (CART) and Random Forest machine learning algorithms for classification for educational purposes.

## Decision Tree

### Implementation

The algorithm used in the implementation is CART (classification and regression tree).
Splits are evaluated using Gini impurity. The split with the lowest weighted Gini impurity is chosen:
`(left_count * gini_left) + (right_count * gini_right)`.
Candidate splits are evaluated using mid-points between sorted distinct observations for the thresholds.

### Stopping criteria:

- All remaining observations are of the same class
- All feature values are identical within a node (class with the most observations is assigned to the leaf node in this case, or randomly in case of a tie - `self.random_state`)

### Limitations:

- No configurable hyperparameters
- No pre-pruning or post-pruning
- No regression
- Only numerical features

## Random Forest

### Implementation

This algorithm uses N decision trees from the implementation above, except every node gets a random sample of `sqrt(len(features))` instead of the whole feature space.
New objects are given the class predicted by the most trees (chosen randomly in case of a tie). Each tree is given a bootstrapped sample of the original dataset.

## Limitations

- No configurable hyperparameters (except number of trees)
- No pre-pruning or post-pruning
- No regression
- Only numerical features
- Slow on larger datasets