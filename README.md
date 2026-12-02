# historic_ml

Jupyter notebooks built from the code in a ChatGPT study chat ("Easiest Python Code"). Every notebook was executed end-to-end and the outputs are saved in the `.ipynb` files.

| Notebook | Topic | Dataset | Result (saved run) |
|---|---|---|---|
| `notebooks/exp2_logistic_regression.ipynb` | Experiment 2 - Logistic Regression (medical diagnosis) | Breast Cancer (sklearn) | Accuracy 0.974 |
| `notebooks/multinomial_nb_spam_detection.ipynb` | MultinomialNB + CountVectorizer (the chat only had a 4-line snippet; wrapped into a full example) | 20 newsgroups, 2 classes (sklearn) | Accuracy 0.944 |
| `notebooks/exp5_polynomial_regression_sgd.ipynb` | Experiment 5 - Polynomial regression + learning rate + regularization (SGD) | Adult income (OpenML) | Accuracy 0.798 |
| `notebooks/lab5_mlp_vs_cnn_leaf.ipynb` | Lab 5 - Feedforward NN (MLP) vs CNN on leaf images | Synthetic Healthy/Diseased leaf images (auto-generated; use a real `leaf_dataset/` folder if you have one) | MLP 61.7%, CNN 71.7% |

## Run
```
pip install -r requirements.txt
jupyter lab
```
The chat code is used unchanged. Small additions: dataset-generation cells for the leaf notebook, and a wrapped example for the MultinomialNB snippet.
`build_notebooks.py` regenerates the notebooks (without outputs).
