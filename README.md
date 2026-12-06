<div align="center">

# Predicting Matric Learners' Average Marks

**Statistical modelling of how study habits, school type and family background relate to NSC marks**

*STTN 327, North-West University*

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![R](https://img.shields.io/badge/R-276DC3?style=for-the-badge&logo=r&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white) ![statsmodels](https://img.shields.io/badge/statsmodels-4B5563?style=for-the-badge) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white) ![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge)

</div>

## 📖 Overview

We study how much measurable factors, such as study time, attendance, class size, sleep, school type and parental education, explain differences in learners' average matric (NSC) marks. Two models are built: a multiple linear regression that predicts the average mark, and a logistic regression that predicts pass (average mark of 50% or more) or fail.

## 🔎 Key findings

- Study hours, attendance and sleep go with higher marks in both models
- Public-school learners score about 2.1 marks lower than private-school learners
- Each extra learner in a class goes with about 0.11 fewer marks
- Higher parental education adds about 3.6 to 4.0 marks compared with basic education
- Income, commute and area are not significant once the other variables are included
- Rural learners score significantly lower than suburban and urban learners

## 📊 Results

| Model | Performance |
| --- | --- |
| Linear regression | R-squared 0.82, RMSE 4.2 marks, MAE 3.4 marks (test set) |
| Logistic regression | Accuracy 84%, precision 93%, recall 86%, AUC 0.92 (test set) |

## 🧰 Tech stack

`Python` `R` `pandas` `statsmodels` `scikit-learn` `seaborn`

## 🧪 Methodology

1. Clean and merge the raw rural, urban and suburban sheets in R
2. Split the data 80:20 into training and test sets (fixed seed)
3. Explore the training set: distributions, correlations and VIF
4. Run hypothesis tests (t-test, Wilcoxon rank-sum, Kruskal-Wallis with Dunn post hoc)
5. Fit, refine and validate the linear and logistic regression models
6. Evaluate both models on the unseen 20% test set

## 📁 Project structure

```
.
├── data_cleaning.R            # R: combine sheets, fix errors, remove duplicates
├── matric_marks_analysis.py   # Python: split, EDA, tests, models, evaluation
├── requirements.txt           # Python dependencies
├── data/                      # input and output data (not committed)
└── outputs/                   # figures and model metrics (created on run)
```

## 🗂️ Data

The raw workbook (one sheet each for rural, urban and suburban learners) is not included because it contains learner-level records. Place it at data/05 Project - matric_data.xlsx before running the code.


## 👤 Author

Salang Gift, BSc Business Analytics (Data Science), North-West University
