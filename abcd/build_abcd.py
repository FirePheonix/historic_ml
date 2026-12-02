"""Builds the Set A/B/C/D practical notebooks (run from inside the abcd/ folder)."""
import nbformat as nbf

def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return n

KD_CODE = '''import numpy as np

# Dataset
points = {
    'A': (2, 3),
    'B': (5, 4),
    'C': (9, 6),
    'D': (4, 7),
    'E': (8, 1)
}

# Build KD Tree using lower median
def build_tree(data, depth=0):
    if not data:
        return None

    axis = depth % 2

    sorted_data = sorted(
        data.items(),
        key=lambda item: item[1][axis]
    )

    mid = (len(sorted_data) - 1) // 2

    name, point = sorted_data[mid]

    return {
        'name': name,
        'point': point,
        'axis': axis,
        'left': build_tree(
            dict(sorted_data[:mid]), depth + 1
        ),
        'right': build_tree(
            dict(sorted_data[mid + 1:]), depth + 1
        )
    }

# Print the tree
def print_tree(node, level=0):
    if node is None:
        return
    print(" " * level + node['name'], node['point'])
    print_tree(node['left'], level + 2)
    print_tree(node['right'], level + 2)

# Nearest neighbour search: returns (distance, name, point)
def nearest(node, query, best=None):
    if node is None:
        return best

    dist = np.sqrt((query[0] - node['point'][0]) ** 2 + (query[1] - node['point'][1]) ** 2)

    if best is None or dist < best[0]:
        best = (dist, node['name'], node['point'])

    axis = node['axis']
    diff = query[axis] - node['point'][axis]

    near, far = (node['left'], node['right']) if diff <= 0 else (node['right'], node['left'])

    best = nearest(near, query, best)

    # Check the other side only if the splitting line is closer than the best so far
    if abs(diff) < best[0]:
        best = nearest(far, query, best)

    return best

tree = build_tree(points)'''

# ------------------------------------------------------------------ Exp 1
e1 = nb([
("md", """# Set A - Experiment 1: KD-Tree - Nearest Neighbour
**Task:** Construct a KD-Tree, identify the root and children, and find the nearest neighbour of Q = (6, 5).

Install: `pip install numpy`

**Expected output (from paper):** root B, left child A, right child E, nearest point B (5, 4), distance 1.414"""),
("code", KD_CODE),
("code", """print("KD Tree:")
print_tree(tree)

print()
print("Root:", tree['name'])
print("Left Child:", tree['left']['name'])
print("Right Child:", tree['right']['name'])

# Query point
Q = (6, 5)
result = nearest(tree, Q)

print()
print("Nearest Point:", result[1])
print("Coordinates:", result[2])
print("Distance:", round(result[0], 3))"""),
])

# ------------------------------------------------------------------ Exp 2
e2 = nb([
("md", """# Set A - Experiment 2: Linear Regression
**Task:** Predict marks for 6 hours of study and calculate MSE.

Install: `pip install numpy matplotlib scikit-learn`

> The paper lists *Slope 0.76, Intercept 1.92, Predicted 6.48, MSE 0.4832*. Those numbers do not match this dataset:
> least squares on (1,2),(2,4),(3,5),(4,4),(5,6) gives slope 0.8, intercept 1.8, prediction 6.6, MSE 0.48 (see the run below)."""),
("code", """import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Dataset
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 4, 5, 4, 6])

# Create model
model = LinearRegression()

# Train
model.fit(X, y)

# Slope and intercept
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

# Prediction for 6 hours
prediction = model.predict([[6]])

print("Predicted Marks:", prediction[0])

# Calculate MSE
y_pred = model.predict(X)

mse = mean_squared_error(y, y_pred)

print("MSE:", mse)

# Plot
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, y_pred, color='red', label='Regression Line')
plt.scatter([[6]], prediction, color='green', label='Prediction (6 hrs)')
plt.xlabel("Hours studied")
plt.ylabel("Marks")
plt.legend()
plt.show()"""),
])

# ------------------------------------------------------------------ Exp 3
e3 = nb([
("md", """# Set B - Experiment 3: Logistic Regression
**Task:** Predict the probability of passing for X = 3 and X = 5.

Install: `pip install numpy scikit-learn`

**Expected output (from paper):** Coefficient 1.1207, Intercept -3.9223, Probabilities [0.3635 0.8431], Classes [0 1]
(the paper's values use scikit-learn's default regularization C=1.0 - compare with the run below)"""),
("code", """import numpy as np
from sklearn.linear_model import LogisticRegression

# Dataset
X = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)

y = np.array([0, 0, 0, 1, 1, 1])

# Create model
model = LogisticRegression()

# Train
model.fit(X, y)

# Coefficient and intercept
print("Coefficient:", model.coef_[0][0])
print("Intercept:", model.intercept_[0])

# Test values
test = np.array([[3], [5]])

# Predict probabilities
prob = model.predict_proba(test)[:, 1]

# Convert to classes
pred = (prob >= 0.5).astype(int)

print("Probabilities:", prob)
print("Predicted Classes:", pred)"""),
])

# ------------------------------------------------------------------ Exp 4
e4 = nb([
("md", """# Set B - Experiment 4: Decision Tree Classification
**Task:** Predict whether a person will play outdoors based on Weather and Wind.

Install: `pip install pandas scikit-learn`

**Expected output (from paper):** Predictions ['No' 'No' 'Yes' 'Yes' 'No' 'Yes'], Accuracy 100.0 %, New Prediction: Yes"""),
("code", """import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.tree import export_text

# Dataset
X = pd.DataFrame({
    'Weather': [
        'Sunny', 'Sunny', 'Cloudy',
        'Rainy', 'Rainy', 'Cloudy'
    ],
    'Wind': [
        'Weak', 'Strong', 'Weak',
        'Weak', 'Strong', 'Strong'
    ]
})

y = ['No', 'No', 'Yes', 'Yes', 'No', 'Yes']

# Create decision tree
model = make_pipeline(
    OneHotEncoder(handle_unknown='ignore'),
    DecisionTreeClassifier(
        criterion='entropy',
        random_state=42
    )
)

# Train
model.fit(X, y)

# Predictions
pred = model.predict(X)
print("Predictions:", pred)

# Accuracy
accuracy = accuracy_score(y, pred)
print("Accuracy:", accuracy * 100, "%")

# New prediction (Rainy, Weak)
new = pd.DataFrame({'Weather': ['Rainy'], 'Wind': ['Weak']})
print("New Prediction:", model.predict(new)[0])

# Tree rules
encoder = model.steps[0][1]
tree_model = model.steps[1][1]
print()
print(export_text(tree_model, feature_names=list(encoder.get_feature_names_out())))"""),
])

# ------------------------------------------------------------------ Exp 5
e5 = nb([
("md", """# Set C - Experiment 5: Support Vector Machine (SVM)
**Task:** Train a linear SVM, predict all six observations, display support vectors and accuracy.

Install: `pip install numpy scikit-learn`

**Expected output (from paper):** Predictions [0 0 0 1 1 1], Accuracy 100 %, Support vectors [[1,2],[2,1],[4,4]],
Weights [[0.4 0.4]], Intercept [-2.2], Margin 3.5355"""),
("code", """import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Dataset
X = np.array([
    [1, 1],
    [1, 2],
    [2, 1],
    [4, 4],
    [4, 5],
    [5, 4]
])

y = np.array([0, 0, 0, 1, 1, 1])

# Create linear SVM
model = SVC(kernel='linear', C=1)

# Train
model.fit(X, y)

# Predictions
pred = model.predict(X)

print("Predictions:", pred)

# Accuracy
accuracy = accuracy_score(y, pred)

print("Accuracy:", accuracy * 100, "%")

# Support vectors
print("Support Vectors:")
print(model.support_vectors_)

# Weights and bias
print("Weights:", model.coef_)
print("Intercept:", model.intercept_)

# Margin = 2 / ||w||
margin = 2 / np.linalg.norm(model.coef_)
print("Margin:", round(margin, 4))"""),
])

# ------------------------------------------------------------------ Exp 6
e6 = nb([
("md", """# Set C - Experiment 6: Multilayer Perceptron (MLP) - XOR
**Task:** Build a neural network with 2 input neurons, 3 hidden neurons and 1 output neuron to solve XOR.

Install: `pip install numpy scikit-learn`

**Expected output (from paper):** Predictions [0 1 1 0], Training Accuracy 100 %"""),
("code", """import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# XOR Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 0])

# Create MLP
model = MLPClassifier(
    hidden_layer_sizes=(3,),
    activation='tanh',
    solver='lbfgs',
    max_iter=2000,
    random_state=42
)

# Train
model.fit(X, y)

# Predictions
pred = model.predict(X)

print("Predictions:", pred)

# Accuracy
accuracy = accuracy_score(y, pred)

print("Training Accuracy:", accuracy * 100, "%")

# Iterations used
print("Number of Iterations:", model.n_iter_)"""),
])

# ------------------------------------------------------------------ Exp 7
e7 = nb([
("md", """# Set D - Experiment 7: Activation Functions
**Task:** Calculate ReLU, Sigmoid and Tanh for inputs -2, -1, 0, 1, 2.

Install: `pip install numpy`

**Expected output (from paper):**
```
ReLU:    [0. 0. 0. 1. 2.]
Sigmoid: [0.119 0.269 0.5 0.731 0.881]
Tanh:    [-0.964 -0.762 0. 0.762 0.964]
```"""),
("code", """import numpy as np

# Input values
z = np.array([-2, -1, 0, 1, 2])

# ReLU
def relu(x):
    return np.maximum(0, x)

# Sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Tanh
def tanh(x):
    return np.tanh(x)

# Calculate
r = relu(z)
s = sigmoid(z)
t = tanh(z)

# Display results
print("Input:", z)

print("ReLU:", np.round(r, 3))

print("Sigmoid:", np.round(s, 3))

print("Tanh:", np.round(t, 3))"""),
])

# ------------------------------------------------------------------ Exp 8
e8 = nb([
("md", """# Set D - Experiment 8: KD-Tree Variant
**Task:** Same dataset and KD-Tree as Set A (lower-median selection), but find the nearest neighbour of Q = (7, 2).

Install: `pip install numpy`

**Expected output (from paper):** Nearest Point E, Coordinates (8, 1), Distance 1.4142135623730951"""),
("code", KD_CODE),
("code", """# Change query point
Q = (7, 2)

result = nearest(tree, Q)

print("Nearest Point:", result[1])
print("Coordinates:", result[2])
print("Distance:", result[0])"""),
])

for name, n in [("set_a_exp1_kdtree_nearest_neighbour", e1), ("set_a_exp2_linear_regression", e2),
                ("set_b_exp3_logistic_regression", e3), ("set_b_exp4_decision_tree", e4),
                ("set_c_exp5_svm_linear", e5), ("set_c_exp6_mlp_xor", e6),
                ("set_d_exp7_activation_functions", e7), ("set_d_exp8_kdtree_variant", e8)]:
    nbf.write(n, f"{name}.ipynb")
    print("wrote", name)
