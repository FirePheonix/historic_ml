# historic_ml

https://chatgpt.com/share/6b0fbb10-c7d4-83e8-b203-e06c53d7b82d 

Machine-learning lab notebooks. Every notebook was executed end-to-end and the outputs are saved in the `.ipynb` files.

| # | Notebook | Topic | Dataset | Saved result |
|---|---|---|---|---|
| 1 | `notebooks/exp1_exploratory_data_analysis.ipynb` | Exploratory Data Analysis | Titanic (OpenML, small) | summary stats, missing values, plots, correlation |
| 2 | `notebooks/exp2_knn_kdtree.ipynb` | K-Nearest Neighbours with a KD-tree | Wine (sklearn) | Accuracy 0.972; KD-tree ~16x faster than brute force on a 50k-point test |
| 3 | `notebooks/exp3_svm.ipynb` | Support Vector Machine (kernels, C) | Breast Cancer (sklearn) | RBF accuracy 0.982 |
| 4 | `notebooks/exp4_naive_bayes.ipynb` | Naive Bayes (MultinomialNB + CountVectorizer) | 20 newsgroups, 2 classes (sklearn) | Accuracy 0.944 |
| 5 | `notebooks/exp5_mlp_vs_cnn_leaf.ipynb` | Feedforward NN (MLP) vs CNN on leaf images | Synthetic Healthy/Diseased leaves (auto-generated; use a real `leaf_dataset/` folder if you have one) | MLP 61.7%, CNN 71.7% |
| - | `notebooks/extra_logistic_regression_medical.ipynb` | Logistic Regression (medical diagnosis) | Breast Cancer (sklearn) | Accuracy 0.974 |
| - | `notebooks/extra_polynomial_regression_sgd.ipynb` | Polynomial regression + learning rate + regularization (SGD) | Adult income (OpenML) | Accuracy 0.798 |

Exp 5 and the two extras use code from a ChatGPT study chat (unchanged apart from dataset-loading helpers). Exp 1-3 are written fresh.

## Run
```
pip install -r requirements.txt
jupyter lab
```
`build_notebooks.py` regenerates the notebooks (without outputs).

## abcd/ - Practical paper Sets A, B, C & D

One notebook per experiment (executed, outputs saved): `set_a_exp1_kdtree_nearest_neighbour`, `set_a_exp2_linear_regression`, `set_b_exp3_logistic_regression`, `set_b_exp4_decision_tree`, `set_c_exp5_svm_linear`, `set_c_exp6_mlp_xor`, `set_d_exp7_activation_functions`, `set_d_exp8_kdtree_variant`. `abcd/build_abcd.py` regenerates them.

