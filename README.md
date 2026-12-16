# Social Network Behavior Modeling and Prediction

## Overview

This project explores the structure of a real-world social network and investigates the use of machine learning algorithms to predict the type of relationships between users.

The study is based on the **Slashdot social network dataset**, which contains directed relationships between users classified as either friends or enemies.

The main objective is to evaluate and compare different classification algorithms and analyze how class imbalance affects their predictive performance.

## Dataset

The dataset is based on the Slashdot Zoo social network, where users can identify other users as friends or enemies.

- **Source:** [Slashdot](https://slashdot.org/)
- **Dataset:** [Slashdot Social Network – Kaggle](https://www.kaggle.com/datasets/boneacrabonjac/slashdot/data)
- **Number of relationships:** 516,575
- **Features:** SOURCE, TARGET and SIGN
- **Target variable:** Relationship type (friend or enemy).

Each observation represents a directed relationship between two users:

| Feature | Description |
|---|---|
| SOURCE | Source user ID |
| TARGET | Target user ID |
| SIGN | Relationship type (+1 or -1) |

## Methodology

The project follows several stages:

### 1. Data Exploration and Network Analysis

An exploratory analysis is performed to understand the network structure and its main characteristics.

Using [NetworKit](https://networkit.github.io/), the following properties are investigated:

- Degree distribution.
- Connected components.
- Strongly and weakly connected components.
- Degree assortativity.
- K-core decomposition.
- Network density and connectivity.

### 2. Feature Extraction

Network-based features are extracted from the graph using centrality measures.

The features include:

- Degree centrality.
- In-degree centrality.
- Out-degree centrality.
- Eigenvector centrality.
- Authority centrality.
- Hub centrality.
- Betweenness centrality.
- Information centrality.

These measurements are used to construct feature vectors describing the characteristics of the users involved in each relationship.

### 3. Data Preprocessing and Class Balancing

The extracted features are divided into training and testing subsets using a stratified split.

Since the dataset presents a class imbalance problem, two experimental scenarios are considered:

- **Original data:** Models are trained using the original class distribution.
- **SMOTE:** Synthetic Minority Over-sampling Technique is applied to balance the training data.

### 4. Model Training and Evaluation

Five classification algorithms are evaluated:

- Naive Bayes.
- Multilayer Perceptron (Neural Network).
- K-Nearest Neighbors (KNN).
- Decision Tree.
- Random Forest.

Model performance is assessed through stratified cross-validation using the following metrics:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Matthews Correlation Coefficient (MCC).
- Area Under the ROC Curve (AUC).

### 5. Statistical Analysis

Statistical tests are conducted to investigate whether the observed differences in classifier accuracy are statistically significant.

The Shapiro-Wilk test is used to assess normality, followed by the appropriate statistical test:

- ANOVA for normally distributed results.
- Kruskal-Wallis for non-normally distributed results.

## Main Results

The experiments show that tree-based models achieve the strongest overall performance.

Random Forest obtains the best results in both experimental scenarios, while SMOTE provides improvements in several performance metrics.

The following table summarizes selected cross-validation results:

| Classifier | F1-score (Original) | F1-score (SMOTE) | AUC (SMOTE) |
|---|---:|---:|---:|
| Naive Bayes | 0.664 | 0.712 | 0.813 |
| Neural Network | 0.963 | 0.849 | 0.813 |
| KNN | 0.987 | 0.975 | 0.961 |
| Decision Tree | 0.994 | 0.997 | 0.968 |
| Random Forest | **0.997** | **0.997** | **0.996** |

Random Forest achieves the highest MCC under both scenarios (0.955 without SMOTE and 0.966 with SMOTE).

The Kruskal-Wallis test identifies statistically significant differences between classifiers in both scenarios (p < 0.0001).

## Limitations

Several limitations should be considered when interpreting the results:

- The network was simplified for exploratory analysis and to reduce computational costs.
- Most classifiers were evaluated using default hyperparameters.
- Statistical significance was assessed using Accuracy only.
- No post-hoc pairwise statistical analysis was performed.

These limitations provide opportunities for further research and improvement.

## Project Structure

The repository contains the Jupyter notebook and the Python modules used throughout the analysis.

```text
.
├── data/
│   └── slashdot.csv
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── experiments.py
│   └── visualization.py
├── notebooks/
│   └── Modelado_Y_Predicción_del_Comportamiento_en_una_Red_Social.ipynb
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Select the `Python (Slashdot Sign)` kernel.


Open the project notebook and execute the cells in order.

The notebook includes the dataset loading process, exploratory analysis, feature extraction, preprocessing, model evaluation and statistical analysis.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Imbalanced-learn
- NetworKit
- SciPy
- Matplotlib and Seaborn
- Jupyter Notebook
- PyTorch

## References

1. Slashdot. News for nerds, stuff that matters. Retrieved from: https://slashdot.org/
2. boneacrabonjac. Slashdot, 2022. Version 1. Retrieved from: https://www.kaggle.com/datasets/boneacrabonjac/slashdot/data
3. Christian L. Staudt, Aleksejs Sazonovs, and Henning Meyerhenke. Networkit: A tool suite for large-scale complex network analysis. Network Science, 4(4):508–530, 2016. Retrieved from: https://networkit.github.io/index.html
4. Víctor Hugo Masías, Mauricio Valle, Carlo Morselli, Fernando Crespo, Augusto Vargas, and Sigifredo Laengle. Modeling verdict outcomes using social network measures: The watergate and caviar network cases. PLOS ONE, 11(1):1–24, 01 2016.
5. GeeksforGeeks. Smote for imbalanced classification with python, 2024. Retrieved from: https://www.geeksforgeeks.org/machine-learning/smote-for-imbalanced-classification-with-python/
6. F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and E. Duchesnay. Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12:2825–2830, 2011. Retrieved from: https://scikit-learn.org/stable/


