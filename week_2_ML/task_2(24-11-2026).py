# cross validation and data leakage

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score,train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

data=load_breast_cancer()
X=data.data
y=data.target

# data cleaning
print("missing values:",pd.DataFrame(X).isnull().sum().sum())


print("shape:",X.shape)

#--------1.cross validation --------
model=LogisticRegression(max_iter=1000)

# 5 fold cross validation
scores=cross_val_score(model,X,y, cv=5)

print("\nCV scores:",scores)
print("mean:",round(scores.mean(),4))
print("std:",round(scores.std(),4))

# --------2.data leakage-wrong way-------
# before split
scaler_wrong=StandardScaler()
X_wrong=scaler_wrong.fit_transform(X)

# after split
X_train_w,X_test_w,y_train_w,y_test_w=train_test_split(X_wrong,y,test_size=0.2, random_state=42)
m1=LogisticRegression(max_iter=1000)
m1.fit(X_train_w,y_train_w)
acc_wrong=accuracy_score(y_test_w,m1.predict(X_test_w))
print("\nwrong way accuracy (scale before split):",round(acc_wrong,4))

#--------2.data leakage-correct way -------
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
# fit only on train
X_train_good=scaler.fit_transform(X_train)

X_test_good=scaler.transform(X_test)

m2=LogisticRegression(max_iter=1000)
m2.fit(X_train_good,y_train)
acc_good=accuracy_score(y_test, m2.predict(X_test_good))
print("correct way accuracy (fit on train only):", round(acc_good,4))

#---------3.supervised or unsupervised---------
print("\n--- supervised or unsupervised---")
print("spam detection- supervised,because we have spam or not spam label")
print("customer segmentation- unsupervised,because no label,just grouping customers")
print("house price prediction- supervised, because it have price label")
print("anomaly detection- unsupervised,because it finds different data from normal")


#---------- ML Workflow ----------
# 1.collect the data first
# 2. And clean the data
# 3.split the data into train and test
# 4.Teach the model with training data
# 5.Then check the model with test data
# 6.Make it better if result is low
# 7.Finally use it for real work

# Bonus- Target leakage
# -> Take a broadband shop. they want to find who will leave.
# -> They have one column called cancelled_date.It is the date when connection was cut
# -> If customer left,date is there.If customer did not leave,date is empty
# -> Model sees this and learns very fast.Date means left,no date means not left.
# -> so it gets full marks
# -> But for new customers,date is always empty.
# -> so model will say nobody will leave.This is wrong
# ->so cancelled_date is the answer itself.we must remove it before training