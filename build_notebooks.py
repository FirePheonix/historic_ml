"""Builds the .ipynb notebooks from the code in the shared ChatGPT chat."""
import nbformat as nbf

def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return n

# ---------------------------------------------------------------- Exp 2
exp2 = nb([
("md", """# Extra - Logistic Regression for Medical Diagnosis

Dataset: **Breast Cancer** (built into scikit-learn, no download needed).

Steps: load -> split -> scale -> LogisticRegression -> predict -> accuracy + confusion matrix.

Install: `pip install scikit-learn`"""),
("code", """from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 1: Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 3: Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Step 4: Apply Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Prediction
y_pred = model.predict(X_test)

# Step 6: Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Step 7: Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))"""),
("md", """## Viva notes
| Question | Easy answer |
|---|---|
| What is Logistic Regression? | A supervised classification algorithm. |
| What is StandardScaler? | Scales features to mean 0 and std 1. |
| fit() / predict() | Trains the model / predicts the output. |
| Confusion matrix | Shows correct and incorrect predictions per class. |"""),
])

# ---------------------------------------------------------------- Naive Bayes
nbayes = nb([
("md", """# Experiment 4 - Naive Bayes (MultinomialNB text classification / spam detection)

The chat only gave this snippet:

```python
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

It is used with `CountVectorizer()` for text. Below it is wrapped into a full runnable example using the
**20 newsgroups** text dataset (two categories used as a stand-in for spam / ham; downloaded automatically by scikit-learn)."""),
("code", """from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 1: Load text data (2 classes: 'spam-like' commercial ads vs 'ham-like' space talk)
cats = ["misc.forsale", "sci.space"]
news = fetch_20newsgroups(subset="all", categories=cats, remove=("headers", "footers", "quotes"))
texts, y = news.data, news.target
print("Classes:", news.target_names, "| samples:", len(texts))

# Step 2: Text -> word counts
cv = CountVectorizer(stop_words="english")
X = cv.fit_transform(texts)

# Step 3: Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Model (from the chat)
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Step 5: Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))"""),
])

# ---------------------------------------------------------------- Exp 5
exp5 = nb([
("md", """# Extra - Polynomial Regression with Learning Rate and Regularization

Dataset: **Adult income** (OpenML, downloaded automatically by `fetch_openml`).

Key parameters: `degree=2` (polynomial degree), `eta0=0.01` (learning rate), `alpha=0.001` (regularization strength).

Install: `pip install pandas scikit-learn`"""),
("code", """# Optional: use the OS certificate store if available (fixes SSL errors when downloading from OpenML on some machines)
try:
    import truststore; truststore.inject_into_ssl()
except ImportError:
    pass"""),
("code", """import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load Adult dataset
data = fetch_openml("adult", version=2, as_frame=True)
df = data.frame

# Step 2: Select features and target
df = df[['age', 'education-num', 'hours-per-week', 'class']]
df = df.dropna()

X = df[['age', 'education-num', 'hours-per-week']]
y = (df['class'].str.strip() == '>50K').astype(int)

# Step 3: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Polynomial features
poly = PolynomialFeatures(degree=2)
X_train = poly.fit_transform(X_train)
X_test = poly.transform(X_test)

# Step 5: Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Step 6: Apply model
model = SGDClassifier(
    loss='log_loss',
    learning_rate='constant',
    eta0=0.01,
    alpha=0.001,
    random_state=42
)

model.fit(X_train, y_train)

# Step 7: Prediction
y_pred = model.predict(X_test)

# Step 8: Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))"""),
("md", """## Viva notes
- **Regularization** (`alpha`): penalty on large coefficients to prevent overfitting.
- **SGD**: optimizer that updates parameters step by step; `eta0` is the learning rate (step size).
- **PolynomialFeatures**: creates higher-degree features so a linear model can fit nonlinear patterns."""),
])

# ---------------------------------------------------------------- Lab 5 NN vs CNN
LEAF_GEN = '''import os, random
import numpy as np
from PIL import Image, ImageDraw

def make_synthetic_leaf_dataset(root="leaf_dataset", n_per_class=150, size=64, seed=0):
    """Tiny stand-in for a real leaf dataset: Healthy = clean green leaf, Diseased = leaf with brown spots."""
    rng = random.Random(seed)
    for cls in ["Healthy", "Diseased"]:
        os.makedirs(os.path.join(root, cls), exist_ok=True)
        for i in range(n_per_class):
            bg = tuple(rng.randint(200, 255) for _ in range(3))
            img = Image.new("RGB", (size, size), bg)
            d = ImageDraw.Draw(img)
            g = (rng.randint(20, 80), rng.randint(110, 180), rng.randint(20, 80))
            cx, cy = size // 2 + rng.randint(-5, 5), size // 2 + rng.randint(-5, 5)
            w, h = rng.randint(14, 22), rng.randint(22, 30)
            d.ellipse([cx - w, cy - h, cx + w, cy + h], fill=g)
            d.line([cx, cy - h, cx, cy + h], fill=(10, 80, 10), width=1)
            if cls == "Diseased":
                for _ in range(rng.randint(3, 7)):
                    sx, sy, r = cx + rng.randint(-w, w), cy + rng.randint(-h, h), rng.randint(2, 5)
                    d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(rng.randint(90, 140), rng.randint(50, 80), 20))
            img = img.rotate(rng.randint(0, 359), fillcolor=bg)
            arr = np.asarray(img).astype(np.int16) + np.random.RandomState(rng.randint(0, 10**6)).randint(-15, 15, (size, size, 3))
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(os.path.join(root, cls, f"{i}.png"))

if not os.path.isdir("leaf_dataset"):
    print("leaf_dataset/ not found -> generating a small synthetic leaf dataset")
    make_synthetic_leaf_dataset()
else:
    print("Using existing leaf_dataset/ folder")'''

lab5 = nb([
("md", """# Experiment 5 - Feedforward Neural Network (MLP) vs CNN on leaf images

Train a plain feedforward network and a CNN on the same leaf images and compare their accuracy.

Expected folder layout: `leaf_dataset/<class_name>/*.jpg`. If `leaf_dataset/` does not exist, a **small synthetic
Healthy/Diseased leaf dataset** is generated so the notebook runs end-to-end anywhere. Drop in a real dataset
(e.g. PlantVillage) with the same layout to use real images.

Install: `pip install torch torchvision pillow`"""),
("code", LEAF_GEN),
("code", """import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

torch.manual_seed(42)

# Step 1: Load leaf dataset
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

data = datasets.ImageFolder("leaf_dataset", transform=transform)

# Step 2: Split data
train_size = int(0.8 * len(data))
test_size = len(data) - train_size

train_data, test_data = random_split(data, [train_size, test_size])

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32)

# Number of classes
classes = len(data.classes)
print("Classes:", data.classes, "| train:", train_size, "| test:", test_size)"""),
("code", """# Step 3: Build Feedforward Neural Network
mlp = nn.Sequential(
    nn.Flatten(),
    nn.Linear(3 * 64 * 64, 128),
    nn.ReLU(),
    nn.Linear(128, classes)
)

# Step 4: Build CNN
cnn = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Linear(32 * 16 * 16, 128),
    nn.ReLU(),
    nn.Linear(128, classes)
)"""),
("code", """# Step 5: Train and evaluate both models
def train(model):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):
        for x, y in train_loader:
            output = model(x)
            loss = loss_fn(output, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

# Step 6: Calculate accuracy
def accuracy(model):
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in test_loader:
            output = model(x)
            pred = output.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    return 100 * correct / total

# Step 7: Compare models
train(mlp)
print("MLP Accuracy:", accuracy(mlp))

train(cnn)
print("CNN Accuracy:", accuracy(cnn))"""),
("md", """## Concepts
- **Flatten**: 64x64x3 image -> one list of 12,288 numbers.
- **ReLU**: negatives -> 0, positives unchanged.
- **Conv2d**: scans the image with small filters to find edges/spots/shapes.
- **MaxPool2d**: shrinks the feature map, keeps strongest signals.
- **Epoch**: one full pass through the training data (5 here).

**Result:** both networks were trained on the same leaf images and accuracies compared. CNNs usually win on images
because they extract spatial features, but this is not guaranteed - it depends on the data and training."""),
])

# ---------------------------------------------------------------- Exp 1 EDA
exp1 = nb([
("md", """# Experiment 1 - Exploratory Data Analysis (EDA)

A small dataset, kept simple: the **Titanic** passenger data (downloaded from OpenML, ~1300 rows).
EDA steps: look at the data -> summary stats -> missing values -> distributions -> relationships -> correlation.

Install: `pip install pandas matplotlib scikit-learn`"""),
("code", """# Optional: use the OS certificate store if available (fixes SSL errors on some machines)
try:
    import truststore; truststore.inject_into_ssl()
except ImportError:
    pass

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

# Step 1: Load data
df = fetch_openml("titanic", version=1, as_frame=True, parser="liac-arff").frame
df = df[['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']]
df['survived'] = df['survived'].astype(int)
df['pclass'] = df['pclass'].astype(int)"""),
("code", """# Step 2: First look
print("Shape:", df.shape)
df.head()"""),
("code", """# Step 3: Data types and summary statistics
df.info()
df.describe()"""),
("code", """# Step 4: Missing values
print(df.isnull().sum())"""),
("code", """# Step 5: Handle missing values
df['age'] = df['age'].fillna(df['age'].median())
df['fare'] = df['fare'].fillna(df['fare'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
print("Missing after cleaning:", df.isnull().sum().sum())"""),
("code", """# Step 6: Distributions (univariate)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df['age'].hist(bins=30, ax=ax[0]);  ax[0].set_title("Age")
df['fare'].hist(bins=30, ax=ax[1]); ax[1].set_title("Fare")
df['sex'].value_counts().plot(kind='bar', ax=ax[2]); ax[2].set_title("Sex")
plt.show()"""),
("code", """# Step 7: Relationships with survival (bivariate)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df.groupby('sex')['survived'].mean().plot(kind='bar', ax=ax[0]);    ax[0].set_title("Survival rate by sex")
df.groupby('pclass')['survived'].mean().plot(kind='bar', ax=ax[1]); ax[1].set_title("Survival rate by class")
df.boxplot(column='age', by='survived', ax=ax[2]);                  ax[2].set_title("Age vs survived")
plt.suptitle("")
plt.show()"""),
("code", """# Step 8: Correlation heatmap (numeric columns)
corr = df.select_dtypes('number').corr()
plt.figure(figsize=(6, 5))
plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=45)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Correlation matrix")
plt.show()
corr['survived'].sort_values()"""),
("md", """## Conclusions
- Women survived far more often than men; 1st class far more than 3rd class.
- `age` had missing values (filled with the median).
- Survival correlates most with passenger class and fare (higher fare = better chance)."""),
])

# ---------------------------------------------------------------- Exp 2 KNN + KD tree
exp2k = nb([
("md", """# Experiment 2 - K-Nearest Neighbours with a KD-Tree

KNN predicts the class of a point by majority vote of its *k* nearest training points. A **KD-tree** is a
space-partitioning data structure that finds those neighbours quickly, without comparing against every point (brute force).

Dataset: **Wine** (built into scikit-learn).

Install: `pip install scikit-learn`"""),
("code", """import time
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KDTree
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 1: Load dataset
data = load_wine()
X, y = data.data, data.target

# Step 2: Split + scale (KNN uses distances, so scaling matters)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)"""),
("code", """# Step 3: KNN using a KD-tree
model = KNeighborsClassifier(n_neighbors=5, algorithm='kd_tree')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))"""),
("code", """# Step 4: Choose the best k
for k in [1, 3, 5, 7, 9, 11]:
    m = KNeighborsClassifier(n_neighbors=k, algorithm='kd_tree').fit(X_train, y_train)
    print(f"k={k:2d}  accuracy={m.score(X_test, y_test):.3f}")"""),
("code", """# Step 5: Use the KD-tree directly: find the 3 nearest training points of one test sample
tree = KDTree(X_train, leaf_size=10)
dist, idx = tree.query(X_test[:1], k=3)
print("Nearest neighbour indices:", idx[0])
print("Distances:", dist[0].round(3))
print("Their classes:", y_train[idx[0]], "| true class of test sample:", y_test[0])"""),
("code", """# Step 6: KD-tree vs brute force - same answers, different speed (shown on a bigger random dataset)
rng = np.random.RandomState(0)
big_X = rng.rand(50000, 3)
big_y = (big_X.sum(axis=1) > 1.5).astype(int)
queries = rng.rand(2000, 3)

for algo in ['brute', 'kd_tree']:
    m = KNeighborsClassifier(n_neighbors=5, algorithm=algo).fit(big_X, big_y)
    t = time.time(); m.predict(queries)
    print(f"{algo:8s} predict time: {time.time() - t:.3f}s")"""),
("md", """## Viva notes
- **KNN**: lazy, supervised; predicts by majority vote of the k closest points.
- **KD-tree**: binary tree that splits the space one dimension at a time -> fast neighbour search (best for low dimensions).
- Small k = noisy/overfit; large k = smoother/underfit.
- Always scale features first because KNN depends on distance."""),
])

# ---------------------------------------------------------------- Exp 3 SVM
exp3 = nb([
("md", """# Experiment 3 - Support Vector Machine (SVM)

SVM finds the boundary (hyperplane) that separates classes with the **maximum margin**. Kernels let it separate non-linear data.

Dataset: **Breast Cancer** (built into scikit-learn).

Install: `pip install scikit-learn`"""),
("code", """from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load dataset
data = load_breast_cancer()
X, y = data.data, data.target

# Step 2: Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Step 4: Train SVM
model = SVC(kernel='rbf', C=1.0, gamma='scale')
model.fit(X_train, y_train)

# Step 5: Predict + evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=data.target_names))"""),
("code", """# Step 6: Compare kernels
for kernel in ['linear', 'poly', 'rbf', 'sigmoid']:
    m = SVC(kernel=kernel).fit(X_train, y_train)
    print(f"{kernel:8s} accuracy = {m.score(X_test, y_test):.4f}")"""),
("code", """# Step 7: Effect of C (regularization) with the linear kernel
for C in [0.01, 0.1, 1, 10, 100]:
    m = SVC(kernel='linear', C=C).fit(X_train, y_train)
    print(f"C={C:<6} accuracy = {m.score(X_test, y_test):.4f}  support vectors = {m.n_support_.sum()}")"""),
("md", """## Viva notes
- **Hyperplane**: decision boundary; **margin**: gap between it and the closest points; **support vectors**: those closest points.
- **Kernel**: trick to handle non-linear data (linear, poly, rbf, sigmoid).
- **C**: high C = less tolerance for misclassification (risk of overfit); low C = wider margin.
- Scaling is important for SVM."""),
])

for name, n in [("exp1_exploratory_data_analysis", exp1), ("exp2_knn_kdtree", exp2k),
                ("exp3_svm", exp3), ("exp4_naive_bayes", nbayes),
                ("exp5_mlp_vs_cnn_leaf", lab5),
                ("extra_logistic_regression_medical", exp2), ("extra_polynomial_regression_sgd", exp5)]:
    nbf.write(n, f"notebooks/{name}.ipynb")
    print("wrote", name)
