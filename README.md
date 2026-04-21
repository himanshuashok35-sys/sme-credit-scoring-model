# SME Credit Scoring Model

A end-to-end credit risk model for SME loan default prediction, built using 
logistic regression and XGBoost. Developed as part of a broader initiative 
to bridge traditional credit underwriting expertise with quantitative 
modelling and automated decisioning.

## Business Context

In SME lending, default prediction models serve two functions: capital 
allocation (how much to lend) and risk appetite management (who to lend to). 
This model replicates the core logic of an automated underwriting engine - 
taking borrower characteristics as inputs and outputting a probability of 
default (PD).

The dataset contains 1,000 loan applicants with 10 features including 
account behaviour, loan duration, employment status, and purpose.

## Methodology

### Data Treatment
- Missing values in `Saving accounts` (18%) and `Checking account` (39%) 
  were treated as a separate category (`none`) rather than dropped.
- **Credit risk rationale:** Absence of a checking or savings account is 
  itself a risk signal — it indicates limited banking history and reduced 
  liquidity buffer. Dropping these rows would introduce selection bias.

### Models
Two models were trained and validated on an 80/20 train-test split:

| Model | Accuracy | AUC-ROC | Bad Loans Caught | False Negatives |
|-------|----------|---------|-----------------|-----------------|
| Logistic Regression | 76% | 0.743 | 20/59 | 39 |
| XGBoost | 76% | 0.763 | 25/59 | 34 |

XGBoost outperforms logistic regression on the metrics that matter most in 
credit risk: AUC-ROC (discrimination power) and bad loan detection rate.

### Why AUC-ROC matters more than accuracy
A model that predicts every applicant as "good" would achieve 70% accuracy 
on this dataset (given the 70/30 good/bad split) - but would catch zero 
defaults. AUC-ROC measures true discrimination power across all decision 
thresholds, which is the standard validation metric used by regulators and 
credit committees.

## Feature Importance

![Feature Importance](feature_importance.png)

| Feature | Importance | Credit Risk Interpretation |
|---------|------------|---------------------------|
| Checking account | 28.2% | Transaction behaviour is the strongest predictor of repayment capacity - consistent with EWS monitoring logic |
| Job | 11.6% | Employment stability drives repayment likelihood |
| Saving accounts | 9.5% | Liquidity buffer - maps directly to LGD assessment |
| Duration | 9.4% | Longer tenor increases cumulative default probability |
| Credit amount | 7.4% | Size alone is a weak predictor - behaviour dominates |

## Model Validation

![ROC Curve](roc_curve.png)

Both models clear the industry baseline of 0.70 AUC-ROC. XGBoost achieves 
0.763 on a 10-variable dataset with no feature engineering - a credible 
baseline for a production scorecard with richer data inputs.

## False Negative Analysis

In credit risk, **false negatives** (bad loans predicted as good) are more 
costly than false positives (good loans rejected). XGBoost reduces false 
negatives from 39 to 34 compared to logistic regression - a 13% improvement 
on the metric that directly impacts credit loss.

## Tech Stack
- Python 3
- pandas, scikit-learn, XGBoost, matplotlib
- Jupyter Notebook

## Next Steps
- Feature engineering: debt-to-income ratio, utilisation rate
- Threshold optimisation: adjust decision boundary to minimise false negatives
- SHAP values: individual loan explainability for credit committee presentations
- Scorecard banding: translate PD outputs into AAA → D rating scale

## Author
Himanshu Ashok  
Credit Risk Professional | MBA Candidate, TIAS School for Business & Society  
[LinkedIn](https://linkedin.com/in/himanshuashok)# sme-credit-scoring-model
