import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score,f1_score,confusion_matrix,ConfusionMatrixDisplay
from xgboost import XGBClassifier
import joblib

import os
os.makedirs("task4_charts",exist_ok=True)

df=pd.read_csv("Telco-Customer-Churn.csv")
df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors='coerce')
df=df.dropna()
X=df.drop(["customerID","Churn"],axis=1)
y=(df["Churn"]=="Yes").astype(int)

num=X.select_dtypes(include=["int64","float64"]).columns.tolist()
cat=X.select_dtypes(include=["object"]).columns.tolist()
pre=ColumnTransformer([("num",StandardScaler(),num),("cat",OneHotEncoder(handle_unknown='ignore'),cat)])

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scale=(y==0).sum()/(y==1).sum()
model=Pipeline([("pre",pre),("model",XGBClassifier(scale_pos_weight=scale,max_depth=5,learning_rate=0.1, n_estimators=200,eval_metric="logloss",random_state=42))])
model.fit(X_train,y_train)

# evaluate
prob=model.predict_proba(X_test)[:,1]
pred=(prob >= 0.35).astype(int)
print("ROC-AUC:",round(roc_auc_score(y_test,prob),3))
print("F1:", round(f1_score(y_test,pred),3))
print(confusion_matrix(y_test,pred))

# confusion matrix
ConfusionMatrixDisplay.from_predictions(y_test,pred)
plt.title("Confusion Matrix")
plt.savefig("1_confusion_matrix.png")
plt.close()

# this code saves the model
joblib.dump(model,"best_model.pkl")

# predictions.csv
new=X_test.copy()
new["churn_prob"]=prob
new["prediction"]=pred
new.to_csv("predictions.csv", index=False)
print("Done-predictions.csv ready")

# Bonus- SHAP 3 predictions
import shap
names=model.named_steps["pre"].get_feature_names_out()
X_new=model.named_steps["pre"].transform(X_test[:3])
ex=shap.TreeExplainer(model.named_steps["model"])
sv=ex.shap_values(X_new)
shap.summary_plot(sv,X_new,feature_names=names, show=False)
plt.savefig("2_shap.png",bbox_inches="tight")
plt.close()
print("SHAP Done")