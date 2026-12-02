"""Builds the .ipynb notebooks from the code in the shared ChatGPT chat."""
import nbformat as nbf

def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return n

# ---------------------------------------------------------------- Exp 2
exp2 = nb([
("md", """# Experiment 2 - Logistic Regression for Medical Diagnosis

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
("md", """# MultinomialNB - Spam detection (Naive Bayes)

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
("md", """# Experiment 5 - Polynomial Regression with Learning Rate and Regularization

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
("md", """# Lab 5 - Feedforward Neural Network (MLP) vs CNN on leaf images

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

for name, n in [("exp2_logistic_regression", exp2), ("multinomial_nb_spam_detection", nbayes),
                ("exp5_polynomial_regression_sgd", exp5), ("lab5_mlp_vs_cnn_leaf", lab5)]:
    nbf.write(n, f"notebooks/{name}.ipynb")
    print("wrote", name)
