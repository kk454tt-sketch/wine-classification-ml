# Wine Type Classification

A beginner machine learning project that predicts a wine's class (1, 2 or 3) from 13 chemical measurements, using Python, Pandas and Scikit-learn.

## Problem statement

Given the chemical measurements of a wine sample (alcohol, flavanoids, proline, colour intensity and others), can a model predict which of the three wine classes the sample belongs to?

## Dataset

- File: `data/Wine_Recognition_Dataset.xlsx` (sheet `Wine_Data`)
- 178 samples, 13 numeric features, 1 target column (`class`: 1, 2 or 3)
- Class counts: 59 / 71 / 48
- No missing values

## Tools

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook

## Workflow

1. Load and inspect the data with Pandas
2. Exploratory data analysis: class distribution, feature histograms, correlation heatmap
3. Separate features (X) and target (y)
4. Train/test split (80/20, stratified, `random_state=42`)
5. Pipeline: `StandardScaler` + `LogisticRegression`
6. Evaluation: accuracy, precision, recall, F1-score, confusion matrix
7. Experiments: different values of `C`, Random Forest, 5-fold cross-validation

## Key observations from EDA

- Classes are slightly imbalanced (59 / 71 / 48). A model that always guesses the largest class would score about 39.9%, so that is the baseline to beat.
- `alcohol` alone does not separate the classes well, because the class distributions overlap.
- `flavanoids` separates class 3 clearly from class 1.
- `total_phenols` and `flavanoids` are strongly correlated (r = 0.86).

## Results

Logistic Regression on the held-out test set (36 samples):

- Accuracy: **0.972** (35 of 36 correct)
- One class 3 wine was predicted as class 2; every other test sample was classified correctly.

5-fold cross-validation (mean accuracy):

| Model | CV accuracy |
|---|---|
| Logistic Regression, C = 0.1 | 0.983 |
| Logistic Regression, C = 1 | 0.983 |
| Logistic Regression, C = 10 | 0.978 |
| Random Forest (200 trees) | 0.967 |
| Logistic Regression without scaling | 0.961 |

The differences between the models are small (a few samples out of 178), so no model is clearly the best on this dataset. Scaling the features helped, and without it Logistic Regression did not fully converge.

## Project structure

```
wine-classification-ml/
├── data/
│   └── Wine_Recognition_Dataset.xlsx
├── images/
│   ├── class_distribution.png
│   └── confusion_matrix.png
├── wine_classification.ipynb
├── README.md
└── requirements.txt
```

## How to run

```bash
git clone YOUR_REPOSITORY_URL
cd wine-classification-ml
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac / Linux:
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Open `wine_classification.ipynb` and run all cells.

## Limitations

- Small, clean educational dataset (178 samples), so the results are not a guide to real-world performance.
- The test set has only 36 samples, so one wrong prediction changes accuracy by about 2.8 points.
- No external validation or hyperparameter search beyond a few simple experiments.

## Learning note

This is a guided beginner project, built to learn the end-to-end ML workflow with AI tutoring assistance. The next step is an original project on a real-world dataset.
