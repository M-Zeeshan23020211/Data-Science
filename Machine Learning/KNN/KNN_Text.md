# K-Nearest Neighbors (KNN)

## What is KNN?

K-Nearest Neighbors is a **supervised machine learning** algorithm used for both **classification** and **regression**. It makes predictions by finding the **K closest data points** (neighbors) to a new point and letting them "vote" or average their values.

It is called a **lazy learner** because it does no real training. It simply stores the dataset and does the work at prediction time.

**Examples:**
- Classifying a flower species from petal and sepal measurements
- Recommending movies based on similar users
- Predicting a house price from similar nearby houses

---

## How It Works

1. Choose a value for **K** (number of neighbors).
2. Calculate the **distance** from the new point to every point in the training data.
3. Select the **K nearest** points.
4. **Classification:** pick the most common class among the neighbors (majority vote).
   **Regression:** take the average of the neighbors' values.

```
New point ? → look at the 3 closest points → 2 are "Red", 1 is "Blue" → predict "Red"
```

---

## Distance Metrics

The distance metric defines what "close" means. Choosing the right one can strongly affect results.

### 1. Euclidean Distance (default)

The straight-line distance between two points.

```
d(a, b) = √( (a₁ - b₁)² + (a₂ - b₂)² + ... + (aₙ - bₙ)² )
```

- Best for: continuous features on similar scales, low-to-medium dimensions
- Sensitive to feature scale, so **standardize your data**

### 2. Manhattan Distance (L1)

The sum of absolute differences, like walking along city blocks.

```
d(a, b) = |a₁ - b₁| + |a₂ - b₂| + ... + |aₙ - bₙ|
```

- Best for: high-dimensional data, grid-like data, data with outliers
- Less affected by single large differences than Euclidean

### 3. Minkowski Distance

A generalization of Euclidean and Manhattan.

```
d(a, b) = ( Σ |aᵢ - bᵢ|^p )^(1/p)
```

- `p = 1` → Manhattan
- `p = 2` → Euclidean
- Best for: when you want to tune the distance as a hyperparameter

### 4. Chebyshev Distance (L∞)

The largest difference along any single dimension.

```
d(a, b) = max( |a₁ - b₁|, |a₂ - b₂|, ..., |aₙ - bₙ| )
```

- Best for: cases where the biggest single difference matters most (e.g., chessboard king moves)

### 5. Hamming Distance

The number of positions where two values differ.

```
d("karolin", "kathrin") = 3
```

- Best for: categorical or binary features, text strings

### 6. Cosine Distance

Measures the **angle** between two vectors rather than their magnitude.

```
cosine distance = 1 - (a · b) / (‖a‖ · ‖b‖)
```

- Best for: text data, document similarity, recommendation systems, sparse high-dimensional data

### Quick Comparison

| Distance | Formula Idea | Best For |
|----------|--------------|----------|
| **Euclidean** | Straight line | General numeric data |
| **Manhattan** | Sum of absolute differences | High dimensions, outliers |
| **Minkowski** | Generalized (parameter `p`) | Tunable distance |
| **Chebyshev** | Maximum single difference | Max-deviation problems |
| **Hamming** | Count of mismatches | Categorical/binary data |
| **Cosine** | Angle between vectors | Text, sparse data |


---

## Choosing K

- **Small K** (e.g., 1): sensitive to noise, can overfit
- **Large K**: smoother boundaries, can underfit
- Use an **odd K** for binary classification to avoid ties
- Find the best K using **cross-validation**

A common starting point is `K = √n` (where `n` is the number of training samples).



## Pros and Cons

**Advantages**
- Simple and intuitive
- No training phase
- Works for classification and regression
- Naturally handles multi-class problems

**Limitations**
- Slow predictions on large datasets (must compare against all points)
- Requires **feature scaling**
- Struggles in high dimensions (the "curse of dimensionality")
- Sensitive to irrelevant features and class imbalance
- Needs lots of memory (stores all data)

---

## Tips for Better Results

- Always **scale features** (`StandardScaler` or `MinMaxScaler`)
- Tune **K** and the **distance metric** with cross-validation
- Try `weights="distance"` so closer neighbors have more influence
- Remove irrelevant features or reduce dimensions (e.g., PCA)
- Use `kd_tree` or `ball_tree` for faster searches on larger data

---

## Further Reading

- [Scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
- [Scikit-learn: KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
