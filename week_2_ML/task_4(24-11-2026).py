import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer,load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data=load_breast_cancer()
X=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target

# split data 80/20

X_train,X_test,y_train,y_test=train_test_split(X,y, test_size=0.2,random_state=42)
model=LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)

pred=model.predict(X_test)
print("Accuracy:",accuracy_score(y_test,pred))

# probabilities for first 5 test rows
proba=model.predict_proba(X_test[:5])
print("Probabilities for first 5 rows:")
print(proba)
print("Predict using predict:")
print(model.predict(X_test[:5]))
print("True values:")
print(y_test[:5])

# change threshold
proba_all=model.predict_proba(X_test)[:,1]

pred_05=(proba_all>=0.5).astype(int)
pred_03=(proba_all>=0.3).astype(int)

print("Predictions with 0.5 threshold, first 10:")
print(pred_05[:10])
print("Predictions with 0.3 threshold, first 10:")
print(pred_03[:10])
print("How many positives with 0.5:", np.sum(pred_05==1))
print("How many positives with 0.3:", np.sum(pred_03==1))

iris=load_iris()
X2=iris.data
y2=iris.target

X2_train,X2_test,y2_train,y2_test=train_test_split(X2,y2,test_size=0.2,random_state=42)

model2=LogisticRegression(max_iter=1000)
model2.fit(X2_train,y2_train)

# probability table for 3 flowers
proba_iris=model2.predict_proba(X2_test[:3])
print("Iris probability table for 3 flowers:")
print(pd.DataFrame(proba_iris,columns=iris.target_names))
print("Predicted flowers:")
print(model2.predict(X2_test[:3]))
print("True flowers:")
print(y2_test[:3])

# Bonus
thresholds=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
counts=[]
for t in thresholds:
    p=(proba_all>=t).astype(int)
    counts.append(np.sum(p==1))
plt.plot(thresholds,counts,marker="o")
plt.xlabel("Threshold")
plt.ylabel("Number of positive predictions")
plt.title("Threshold vs positive predictions")
plt.show()

# 1.class label only says yes or no,but probability says how sure the model is
# 2.If probability is 0.51 and 0.99,both are yes,but 0.99 is more sure
# 3.Threshold can be changed like 0.3 or 0.5 based on what is needed