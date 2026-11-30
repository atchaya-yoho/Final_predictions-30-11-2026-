# problem
-> company is losing customers. so we want to find which customers will leave

# data
-> 7043 customers,21 columns.only 26% customers left,so data is not balanced

# method
-> I tried logistic,random forest, and xgboost.I selected xgboost as model as best model
-> I used scale_pos_weight for imbalance and threshold 0.35 to catch more churn customers

# results
ROC-AUC
->f1 score:0.59
confusion matrix:
-> True negative:675
-> False positive:358
-> False Negative:66
-> True Positive:308

Model caught 308 churn customers correctly and missed only 66

# limitations
-> Data is from one time only.customer behaviour can change.some totalcharges values were missing

# recommendations
-> call customers with churn prob more than 0.35
-> give offer to month to month and high bill customers
-> give free tech support to customers who do not have it