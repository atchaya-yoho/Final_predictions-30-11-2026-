import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import os

from sklearn.model_selection import train_test_split,cross_val_score,StratifiedKFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score,f1_score

if not os.path.exists("task2_charts"):
    os.makedirs("task2_charts")

df=pd.read_csv("Telco-Customer-Churn.csv")
df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
df=df.dropna()

# ------ 4 new features ------
print("--- New Features ---")

# tenure group
def tenure_group(x):
    if x<12:
        return "0-1 Year"
    elif x<24:
        return "1-2 Years"
    elif x<48:
        return "2-4 Years"
    else:
        return "4+ Years"

df["tenure_group"]=df["tenure"].apply(tenure_group)

# spend per month- total/tenure
df["spend_per_month"]=df["TotalCharges"]/(df["tenure"]+1)

# count of services
service_cols=["PhoneService","InternetService","OnlineBackup","DeviceProtection",
              "TechSupport","StreamingTV","StreamingMovies"]
df["service_count"]=0
for c in service_cols:
    df["service_count"]=df["service_count"]+(df[c]=="Yes").astype(int)

# long tenure + high bill
df["high_value"]=((df["tenure"]>24) & (df["MonthlyCharges"]>70)).astype(int)
print(df[["tenure_group","spend_per_month","service_count","high_value"]].head())

# tenure group vs churn
plt.figure()
pd.crosstab(df["tenure_group"],df["Churn"],normalize="index").plot(kind="bar")
plt.title("Tenure Group vs Churn")
plt.ylabel("Proportion")
plt.tight_layout()
plt.savefig("task2_charts/1_tenure_group.png")
plt.close()

# service count
plt.figure()
df.groupby("service_count")["Churn"].apply(lambda x:(x=="Yes").mean()).plot(kind="bar",color="green")
plt.title("Service Count vs Churn Rate")
plt.xlabel("No of Services")
plt.ylabel("Churn Rate")
plt.tight_layout()
plt.savefig("task2_charts/2_service_count.png")
plt.close()

# ------ pipeline -------
X=df.drop(["customerID","Churn"],axis=1)
y=(df["Churn"]=="Yes").astype(int)

num_cols=X.select_dtypes(include=["int64","float64"]).columns.tolist()
cat_cols=X.select_dtypes(include=["object"]).columns.tolist()

pre=ColumnTransformer([
    ("num",StandardScaler(),num_cols),
    ("cat",OneHotEncoder(handle_unknown='ignore'),cat_cols)
])

#  ------ Models + 5 fold CV ------
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

models={
    "Dummy":Pipeline([("pre",pre),("model",DummyClassifier(strategy="most_frequent"))]),
    "Logistic Regression":Pipeline([("pre",pre),("model",LogisticRegression(max_iter=1000))]),
    "Random Forest":Pipeline([("pre",pre),("model",RandomForestClassifier(n_estimators=100,random_state=42))])
}

results=[]
for name,pipe in models.items():
    roc=cross_val_score(pipe,X,y,cv=cv,scoring="roc_auc").mean()
    f1=cross_val_score(pipe,X,y,cv=cv,scoring="f1").mean()
    print(name, "ROC:",round(roc,3), "F1:",round(f1,3))
    results.append([name,round(roc,3),round(f1,3)])

res_df=pd.DataFrame(results,columns=["Model","CV ROC-AUC","CV F1"])
res_df.to_csv("task2_charts/results_table.csv",index=False)
print(res_df)

# ROC Comparison
plt.figure()
plt.bar(res_df["Model"],res_df["CV ROC-AUC"],color=["grey","skyblue","orange"])
plt.title("CV ROC-AUC Comparision")
plt.ylabel("ROC-AUC")
plt.ylim(0,1)
for i,v in enumerate(res_df["CV ROC-AUC"]):
    plt.text(i, v+0.02, str(v))
plt.tight_layout()
plt.savefig("task2_charts/3_roc_comparision.png")
plt.close()

# f1 comparision
plt.figure()
plt.bar(res_df["Model"],res_df["CV F1"],color=["grey","skyblue","orange"])
plt.title("CV F1 Comparision")
plt.ylabel("F1 Score")
plt.ylim(0,1)
for i,v in enumerate(res_df["CV F1"]):
    plt.text(i, v+0.02, str(v))
plt.tight_layout()
plt.savefig("task2_charts/4_f1_comparision.png")
plt.close()

# results table
fig,ax=plt.subplots(figsize=(7,2))
ax.axis("off")
t=ax.table(cellText=res_df.values,colLabels=res_df.columns, loc="center", cellLoc="center")
t.scale(1, 1.8)
plt.title("Results Table- Baseline Models")
plt.tight_layout()
plt.savefig("task2_charts/5_results_table.png",dpi=200,bbox_inches="tight")
plt.close()

print("Done! 5 images saved in task2_charts")