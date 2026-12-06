"""
Predicting Matric Learners' Average Marks  (STTN 327 - Group 5)
================================================================
End-to-end statistical analysis of matric (NSC) results:

    1. Split the cleaned data 80:20 into training and test sets
    2. Exploratory data analysis (EDA) on the training set
    3. Hypothesis tests (school type, area, income, study hours)
    4. Multiple linear regression - predicts the average mark
    5. Logistic regression        - predicts pass (>= 50) vs fail
    6. Evaluation of both models on the unseen test set

Usage
-----
    python matric_marks_analysis.py                       # uses data/cleaned_data.xlsx
    python matric_marks_analysis.py --data path/to/file.xlsx
    python matric_marks_analysis.py --show                # also open plot windows

Input   : cleaned dataset produced by data_cleaning.R (data/cleaned_data.xlsx)
Output  : data/train_set.xlsx, data/test_set.xlsx, data/test_set_clean.xlsx,
          outputs/figures/*.png, outputs/model_metrics.csv
"""

import argparse
import sys
from pathlib import Path

import matplotlib

SHOW_PLOTS = "--show" in sys.argv
if not SHOW_PLOTS:
    matplotlib.use("Agg")  # headless: save figures to disk instead of opening windows

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2, kruskal, levene, norm, ranksums, shapiro, ttest_ind
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan, spec_white
from statsmodels.stats.outliers_influence import variance_inflation_factor

# =============================================================================
# Configuration
# =============================================================================
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"

RANDOM_SEED = 42      # fixed seed so every group member gets the same split
TEST_SIZE = 0.20
ALPHA = 0.05
PASS_MARK = 50        # avg_mark >= 50 counts as a pass

NUMERIC_COLS = ["avg_mark", "study_hours", "income", "attend",
                "commute", "num_learners", "sleep"]
PREDICTORS = ["study_hours", "income", "attend", "commute", "num_learners", "sleep"]
CATEGORICAL_COLS = ["school", "mother_ed", "father_ed", "Area"]

EDUCATION_SHORT = {
    "No-school": "None",
    "Basic education(NQF levels 1 to 4)": "Basic",
    "TVET(NQF levels 2-6)": "TVET",
    "Higher education(NQF levels 1 to 5)": "Higher",
}
EDUCATION_ORDER = ["None", "Basic", "TVET", "Higher"]
AREA_ORDER = ["rural", "urban", "suburban"]

# Model formulas
FULL_LINEAR = ("avg_mark ~ study_hours + income + attend + commute + num_learners"
               " + sleep + C(school) + C(mother_ed) + C(father_ed) + C(Area)")
FINAL_LINEAR = ("avg_mark ~ study_hours + attend + num_learners + sleep"
                " + C(school) + C(mother_ed) + C(father_ed)")
FULL_LOGISTIC = ("passed ~ study_hours + income + attend + commute + num_learners"
                 " + sleep + C(school) + C(mother_ed) + C(father_ed) + C(Area)")
REDUCED_LOGISTIC = ("passed ~ study_hours + attend + commute + sleep"
                    " + C(school) + C(Area)")
FINAL_LOGISTIC = "passed ~ study_hours + attend + sleep + C(school)"

# Rows flagged as extreme outliers in the written report (for a sanity check only)
REPORTED_OUTLIER_ROWS = {510, 548}


# =============================================================================
# Helpers
# =============================================================================
def heading(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def save_figure(name):
    """Save the current figure to outputs/figures and optionally display it."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / name, dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close("all")


def decision(p_value):
    return "reject H0" if p_value < ALPHA else "do not reject H0"


def add_pass_flag(df):
    df = df.copy()
    df["passed"] = (df["avg_mark"] >= PASS_MARK).astype(int)
    return df


def drop_invalid_records(df):
    """Remove records with impossible values (mark/attendance outside 0-100, sleep > 24h)."""
    valid = (
        df["avg_mark"].between(0, 100)
        & df["attend"].between(0, 100)
        & df["sleep"].between(0, 24)
    )
    print(f"Invalid records removed: {int((~valid).sum())}")
    return df.loc[valid].reset_index(drop=True)


def vif_from_model(model):
    """Variance inflation factors for every predictor in a fitted statsmodels model."""
    exog = model.model.exog
    names = model.model.exog_names
    return pd.Series(
        [variance_inflation_factor(exog, i) for i in range(1, exog.shape[1])],
        index=names[1:], name="VIF",
    ).round(3)


# =============================================================================
# 1. Data split
# =============================================================================
def split_data(cleaned_path):
    """Split the cleaned dataset 80:20 and save both parts for the whole group."""
    df = pd.read_excel(cleaned_path)

    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED, shuffle=True
    )

    heading("1. DATA SPLIT")
    print(f"Full dataset: {df.shape}")
    print(f"Train set:    {train_df.shape}  ({len(train_df) / len(df):.1%})")
    print(f"Test set:     {test_df.shape}  ({len(test_df) / len(df):.1%})")

    DATA_DIR.mkdir(exist_ok=True)
    train_df.to_excel(DATA_DIR / "train_set.xlsx", index=False)
    test_df.to_excel(DATA_DIR / "test_set.xlsx", index=False)
    print("Saved data/train_set.xlsx and data/test_set.xlsx")

    # Re-read so row labels run 0..n-1 (matches how the files are reloaded later)
    return (pd.read_excel(DATA_DIR / "train_set.xlsx"),
            pd.read_excel(DATA_DIR / "test_set.xlsx"))


# =============================================================================
# 2. Exploratory data analysis (training set only)
# =============================================================================
def run_eda(train):
    heading("2. EXPLORATORY DATA ANALYSIS")

    print(train[NUMERIC_COLS].describe())
    print("\nMissing values:\n", train.isnull().sum())

    # Distributions of the numeric variables
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.histplot(train[col], kde=True, ax=ax)
        ax.set_title(col)
    axes[-1].axis("off")
    save_figure("eda_distributions.png")

    # Correlation matrix
    corr = train[NUMERIC_COLS].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix (training set)")
    save_figure("eda_correlation_heatmap.png")
    print("\nCorrelation with avg_mark:\n", corr["avg_mark"].sort_values(ascending=False))

    # Average mark by categorical variable
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, col in zip(axes, ["school", "mother_ed", "father_ed"]):
        sns.boxplot(data=train, x=col, y="avg_mark", ax=ax)
        ax.set_title(f"avg_mark by {col}")
        ax.tick_params(axis="x", rotation=30)
    save_figure("eda_categorical_boxplots.png")

    plt.figure(figsize=(6, 5))
    sns.boxplot(data=train, x="Area", y="avg_mark")
    plt.title("avg_mark by Area")
    save_figure("eda_area_boxplot.png")

    for col in CATEGORICAL_COLS:
        print(f"\n{col} value counts:\n", train[col].value_counts())
        print(f"\navg_mark by {col}:\n",
              train.groupby(col)["avg_mark"].agg(["count", "mean", "median", "std"]).round(1))

    # Multicollinearity among numeric predictors (VIF)
    X = sm.add_constant(train[PREDICTORS].dropna())
    vif = pd.DataFrame({
        "variable": X.columns,
        "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
    })
    print("\nVariance inflation factors:\n", vif.round(3))

    # Distribution shape (kurtosis = heaviness of the tails)
    shape = pd.DataFrame({
        "skewness": train[NUMERIC_COLS].skew(),
        "kurtosis": train[NUMERIC_COLS].kurt(),
    }).round(2)
    print("\nDistribution shape:\n", shape)

    # Violin plots with short, ordered labels
    plot_df = train.copy()
    for col in ["mother_ed", "father_ed"]:
        plot_df[col] = plot_df[col].map(EDUCATION_SHORT)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    sns.violinplot(data=plot_df, x="mother_ed", y="avg_mark", order=EDUCATION_ORDER, ax=axes[0])
    sns.violinplot(data=plot_df, x="father_ed", y="avg_mark", order=EDUCATION_ORDER, ax=axes[1])
    sns.violinplot(data=plot_df, x="school", y="avg_mark", ax=axes[2])
    sns.violinplot(data=plot_df, x="Area", y="avg_mark", order=AREA_ORDER, ax=axes[3])
    for ax, label in zip(axes, ["Mother education", "Father education", "School type", "Area"]):
        ax.set_title(f"avg_mark by {label}")
    save_figure("eda_violins.png")

    # Strongest pairwise relationships
    pairs = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
             .stack().dropna().sort_values())
    print("\nStrongest negative pairs:\n", pairs.head(4).round(2))
    print("\nStrongest positive pairs:\n", pairs.tail(4).round(2))

    # Do mother's and father's education overlap? (relevant to multicollinearity)
    print("\nMother vs father education:\n",
          pd.crosstab(train["mother_ed"], train["father_ed"]))

    # Scatterplots to judge whether trends are logical
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, col in zip(axes.flatten(), PREDICTORS):
        sns.regplot(data=train, x=col, y="avg_mark", scatter_kws={"alpha": 0.5}, ax=ax)
        ax.set_title(f"avg_mark vs {col}")
    save_figure("eda_scatterplots.png")


# =============================================================================
# 3. Hypothesis tests (alpha = 0.05)
# =============================================================================
def compare_two_groups(group_a, group_b, name_a, name_b, variable, reason):
    """
    Compare the mean of `variable` between two groups.
      * Both groups normal (Shapiro-Wilk)  -> Levene test, then t-test
      * Otherwise                          -> Wilcoxon rank-sum test
    """
    print(f"\n--- Does mean {variable} differ between {name_a} and {name_b}? ---")
    print(f"Reason: {reason}")
    print(f"H0: mean {variable} is the same for {name_a} and {name_b}")
    print(f"HA: mean {variable} differs between {name_a} and {name_b}")
    print(f"Mean ({name_a}): {group_a.mean():.4f}   Mean ({name_b}): {group_b.mean():.4f}")

    p_a, p_b = shapiro(group_a).pvalue, shapiro(group_b).pvalue
    print(f"Shapiro-Wilk p-values: {name_a} = {p_a:.4f}, {name_b} = {p_b:.4f}")

    if p_a > ALPHA and p_b > ALPHA:
        equal_var = levene(group_a, group_b).pvalue > ALPHA
        result = ttest_ind(group_a, group_b, equal_var=equal_var)
        test_name = "t-test" + ("" if equal_var else " (Welch)")
    else:
        result = ranksums(group_a, group_b)
        test_name = "Wilcoxon rank-sum test"

    higher = name_a if group_a.mean() > group_b.mean() else name_b
    print(f"{test_name}: statistic = {result.statistic:.4f}, p-value = {result.pvalue:.4f}"
          f"  ->  {decision(result.pvalue)}"
          + (f" ({higher} is higher)" if result.pvalue < ALPHA else ""))


def run_hypothesis_tests(train):
    heading("3. HYPOTHESIS TESTS")
    private = train[train["school"] == "private"]
    public = train[train["school"] == "public"]

    # Test 1: average mark by school type
    compare_two_groups(
        private["avg_mark"], public["avg_mark"], "private", "public", "avg_mark",
        "private schools tend to have smaller classes and more resources.")

    # Test 2: average mark by area (3 groups)
    print("\n--- Does mean avg_mark differ between urban, suburban and rural areas? ---")
    print("Reason: urban learners may have better access to internet, libraries and tutors.")
    print("H0: mean avg_mark is the same in all three areas")
    print("HA: at least one area's mean avg_mark differs")
    areas = {a: train.loc[train["Area"] == a, "avg_mark"] for a in ["suburban", "urban", "rural"]}
    for area, values in areas.items():
        print(f"{area:9s} mean = {values.mean():.4f}   Shapiro p = {shapiro(values).pvalue:.4f}")

    # At least one group is non-normal, so the non-parametric Kruskal-Wallis test is used
    kw = kruskal(*areas.values())
    print(f"Kruskal-Wallis: statistic = {kw.statistic:.4f}, p-value = {kw.pvalue:.4g}"
          f"  ->  {decision(kw.pvalue)}")
    if kw.pvalue < ALPHA:
        print("\nPost hoc: Dunn test with Bonferroni correction")
        print(sp.posthoc_dunn(train, val_col="avg_mark", group_col="Area",
                              p_adjust="bonferroni"))

    # Test 3: household income by school type
    compare_two_groups(
        private["income"], public["income"], "private", "public", "income",
        "private school fees are higher, so these households should earn more.")

    # Test 4: study hours by school type
    compare_two_groups(
        private["study_hours"], public["study_hours"], "private", "public", "study_hours",
        "private schools may place more emphasis on study time.")


# =============================================================================
# 4. Multiple linear regression
# =============================================================================
def residual_diagnostics(model, title, filename):
    """Homoscedasticity (Breusch-Pagan, White), normality (Shapiro-Wilk) and residual plots."""
    res = model.resid
    exog = model.model.exog

    bp_p = het_breuschpagan(res, exog)[1]
    white_p = spec_white(res, exog)[1]
    shapiro_p = shapiro(res).pvalue

    print(f"\nResidual diagnostics - {title}")
    print(f"  Breusch-Pagan  p = {bp_p:.4f}  ({decision(bp_p)}; H0: homoscedastic errors)")
    print(f"  White          p = {white_p:.4f}  ({decision(white_p)}; H0: homoscedastic errors)")
    print(f"  Shapiro-Wilk   p = {shapiro_p:.4g}  ({decision(shapiro_p)}; H0: normal errors)")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    sm.qqplot(res, line="s", ax=axes[0])
    axes[0].set_title(f"Normal Q-Q plot of residuals\n{title}")

    axes[1].hist(res, bins=30, density=True, edgecolor="black", alpha=0.5)
    sns.kdeplot(res, ax=axes[1], label="kernel density")
    mu, sigma = norm.fit(res)
    grid = np.linspace(*axes[1].get_xlim(), 1000)
    axes[1].plot(grid, norm.pdf(grid, mu, sigma), color="orange", linewidth=3,
                 label="normal density")
    axes[1].set_xlabel("Residual")
    axes[1].set_title("Histogram and density of residuals")
    axes[1].legend()

    sns.boxplot(x=res, ax=axes[2])
    axes[2].set_xlabel("Residual")
    axes[2].set_title("Boxplot of residuals")
    save_figure(filename)


def run_linear_model(train):
    """Fit, refine and validate the multiple linear regression. Returns the final fit and data."""
    heading("4. MULTIPLE LINEAR REGRESSION")

    full = smf.ols(FULL_LINEAR, data=train).fit()
    print(full.summary())
    print("\nOverall F-test p-value:", full.f_pvalue)

    # Variables with several coefficients (dummy variables) need a Type II ANOVA
    print("\nType II ANOVA (significance of each variable):")
    print(anova_lm(full, typ=2))

    # Refined model: income, commute and Area are not significant
    final = smf.ols(FINAL_LINEAR, data=train).fit()
    print(final.summary())
    print("\nNested F-test (H0: income = commute = Area = 0):")
    print(anova_lm(final, full))

    print("\nVIF (full model):")
    print(vif_from_model(full))

    # Assumption checks on the refined model
    residual_diagnostics(final, "Final model (all learners)", "linear_diagnostics_before.png")

    # Influential observations: |studentized residual| > 3
    influence = final.get_influence()
    studentized = influence.resid_studentized_external
    cooks_d = influence.cooks_distance[0]
    row_labels = np.asarray(final.model.data.row_labels)
    outlier_rows = [int(r) for r in row_labels[np.abs(studentized) > 3]]

    print(f"\nOutliers (|studentized residual| > 3): {len(outlier_rows)}")
    print(f"Observations with Cook's D > 4/n: {int((cooks_d > 4 / final.nobs).sum())}")
    print(train.loc[outlier_rows])
    if set(outlier_rows) != REPORTED_OUTLIER_ROWS:  # sanity check against the report
        print(f"Note: the written report refers to rows {sorted(REPORTED_OUTLIER_ROWS)}; "
              f"this run flagged rows {sorted(outlier_rows)}.")

    # Corrective measure: remove the outliers and refit
    train_no_outliers = train.drop(index=outlier_rows).reset_index(drop=True)
    final2 = smf.ols(FINAL_LINEAR, data=train_no_outliers).fit()
    print(final2.summary())
    print(f"\nAdjusted R2: {final.rsquared_adj:.3f} -> {final2.rsquared_adj:.3f}")

    residual_diagnostics(final2, "Final model (outliers removed)", "linear_diagnostics_after.png")
    print("\nVIF (final model, outliers removed):")
    print(vif_from_model(final2))

    return final2, train_no_outliers


# =============================================================================
# 5. Logistic regression (pass = avg_mark >= 50)
# =============================================================================
def fit_logistic(formula, data, label):
    model = smf.glm(formula, family=sm.families.Binomial(), data=data).fit()
    mcfadden = 1 - model.deviance / model.null_deviance
    print(f"\n{label}")
    print(model.summary())
    print(f"AIC = {model.aic:.2f}   BIC = {model.bic_llf:.2f}   McFadden R2 = {mcfadden:.4f}")
    return model


def classification_table(y_true, probabilities, cutoff):
    """Counts and row-wise rates (row = actual class, column = predicted class)."""
    predicted = (probabilities >= cutoff).astype(int)
    counts = pd.crosstab(y_true, predicted).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    rates = counts.div(counts.sum(axis=1), axis=0)
    print(f"\nClassification table at cutoff = {cutoff:.3f}")
    print(counts)
    print(rates.round(4))
    print(f"Sensitivity = {rates.loc[1, 1]:.4f}   Specificity = {rates.loc[0, 0]:.4f}")


def run_logistic_model(train):
    """Fit and refine the logistic regression. Returns the final model and Youden cutoff."""
    heading("5. LOGISTIC REGRESSION")

    fit_logistic(FULL_LOGISTIC, train, "Model 1 - all predictors")
    fit_logistic(REDUCED_LOGISTIC, train, "Model 2 - insignificant variables removed")
    final = fit_logistic(FINAL_LOGISTIC, train, "Model 3 - final model")

    # Multicollinearity
    print("\nCorrelation of continuous predictors:")
    print(train[["study_hours", "attend", "sleep"]].corr().round(3))
    print("\nVIF:")
    print(vif_from_model(final))

    # Odds ratios
    odds_ratios = np.exp(final.params.drop("Intercept"))
    print("\nChange in odds of passing per unit increase (%):")
    print(((odds_ratios - 1) * 100).round(2))

    # Goodness of fit (residual deviance test; H0: the model fits)
    p_fit = 1 - chi2.cdf(final.deviance, df=final.df_resid)
    print(f"\nDeviance = {final.deviance:.4f}, df = {final.df_resid}, p-value = {p_fit:.4f}"
          f"  ->  {decision(p_fit)} (model {'fits' if p_fit >= ALPHA else 'does not fit'})")

    # Classification at the default 0.5 cutoff
    probabilities = final.fittedvalues.values
    y = train["passed"].values
    classification_table(y, probabilities, 0.5)

    # ROC curve and AUC
    fpr, tpr, thresholds = roc_curve(y, probabilities)
    roc_auc = auc(fpr, tpr)
    print(f"\nTraining AUC = {roc_auc:.4f}")

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="blue", label=f"ROC curve (area = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic curve (training set)")
    plt.legend(loc="lower right")
    save_figure("logistic_roc_train.png")

    # Optimal cutoff (Youden's J = sensitivity + specificity - 1)
    youden = tpr + (1 - fpr) - 1
    optimal_cutoff = float(thresholds[np.argmax(youden)])
    print(f"Optimal (Youden) cutoff = {optimal_cutoff:.4f}")
    classification_table(y, probabilities, optimal_cutoff)

    return final, optimal_cutoff


# =============================================================================
# 6. Model evaluation on the test set
# =============================================================================
def evaluate_models(linear_model, logistic_model, cutoff, test):
    heading("6. MODEL EVALUATION ON THE TEST SET")
    test = add_pass_flag(test)
    test["pred_avg_mark"] = linear_model.predict(test)
    test["pred_prob_pass"] = logistic_model.predict(test)
    test["pred_passed"] = (test["pred_prob_pass"] >= cutoff).astype(int)

    # ---- Linear model ----
    y_true, y_pred = test["avg_mark"], test["pred_avg_mark"]
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    print("Linear model")
    print(f"  Mean absolute error : {mae:.4f}")
    print(f"  Root mean sq. error : {rmse:.4f}")
    print(f"  R2                  : {r2:.4f}")

    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.figure(figsize=(6, 5))
    plt.scatter(y_true, y_pred, alpha=0.5, edgecolors="k", linewidths=0.3)
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel("Actual average mark")
    plt.ylabel("Predicted average mark")
    plt.title("Linear: actual vs predicted")
    plt.legend()
    save_figure("linear_actual_vs_predicted.png")

    plt.figure(figsize=(6, 5))
    plt.scatter(y_pred, y_true - y_pred, color="red", alpha=0.5)
    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Predicted average mark")
    plt.ylabel("Residual")
    plt.title("Linear: residual plot")
    save_figure("linear_residuals.png")

    # ---- Logistic model ----
    y_cls, pred_cls, prob = test["passed"], test["pred_passed"], test["pred_prob_pass"]
    metrics = {
        "accuracy": accuracy_score(y_cls, pred_cls),
        "precision": precision_score(y_cls, pred_cls),
        "recall": recall_score(y_cls, pred_cls),
        "f1": f1_score(y_cls, pred_cls),
        "auc": roc_auc_score(y_cls, prob),
    }
    print(f"\nLogistic model (cutoff = {cutoff:.3f})")
    for name, value in metrics.items():
        print(f"  {name:10s}: {value:.4f}")

    cm = confusion_matrix(y_cls, pred_cls, labels=[0, 1])
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred Fail", "Pred Pass"],
                yticklabels=["True Fail", "True Pass"])
    plt.title(f"Logistic: confusion matrix\nAccuracy = {metrics['accuracy']:.3f}")
    save_figure("logistic_confusion_matrix.png")

    fpr, tpr, _ = roc_curve(y_cls, prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="blue", label=f"ROC curve (area = {metrics['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Logistic: ROC curve (test set)")
    plt.legend(loc="lower right")
    save_figure("logistic_roc_test.png")

    # Save a one-table summary of the headline metrics
    OUTPUT_DIR.mkdir(exist_ok=True)
    summary = pd.Series({"linear_mae": mae, "linear_rmse": rmse, "linear_r2": r2,
                         **{f"logistic_{k}": v for k, v in metrics.items()}},
                        name="test_set_value").round(4)
    summary.to_csv(OUTPUT_DIR / "model_metrics.csv", header=True)
    print(f"\nMetrics saved to {OUTPUT_DIR / 'model_metrics.csv'}")


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--data", default=str(DATA_DIR / "cleaned_data.xlsx"),
                        help="path to the cleaned dataset (default: data/cleaned_data.xlsx)")
    parser.add_argument("--show", action="store_true", help="display plots as well as saving them")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid")

    train, test = split_data(args.data)

    # Clean the test set (impossible values) and keep a copy for the group
    heading("TEST SET CLEANING")
    test = drop_invalid_records(test)
    test.to_excel(DATA_DIR / "test_set_clean.xlsx", index=False)

    run_eda(train)
    run_hypothesis_tests(train)

    train = add_pass_flag(train)
    linear_model, _ = run_linear_model(train)
    logistic_model, cutoff = run_logistic_model(train)

    evaluate_models(linear_model, logistic_model, cutoff, test)


if __name__ == "__main__":
    main()
