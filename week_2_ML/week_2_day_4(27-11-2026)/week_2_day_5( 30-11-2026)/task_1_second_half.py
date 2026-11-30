import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split,RandomizedSearchCV,StratifiedKFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,f1_score,roc_curve,confusion_matrix
from xgboost import XGBClassifier

if not os.path.exists("task_1_second_half charts"):
    os.makedirs("task_1_second_half charts")

df=pd.read_csv("Telco-Customer-Churn.csv")
df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
df=df.dropna()

X=df.drop(["customerID","Churn"],axis=1)
y=(df["Churn"]=="Yes").astype(int)

num_cols=X.select_dtypes(include=["int64","float64"]).columns.tolist()
cat_cols=X.select_dtypes(include=["object"]).columns.tolist()

pre=ColumnTransformer([
    ("num",StandardScaler(),num_cols),
    ("cat",OneHotEncoder(handle_unknown="ignore"),cat_cols)
])

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

# XGB + imbalance
scale=(y==0).sum()/(y==1).sum()
xgb=Pipeline([
    ("pre",pre),
    ("model",XGBClassifier(scale_pos_weight=scale,eval_metric="logloss",random_state=42))
])

# tuning best 2- logistic+XGB
log_pipe=Pipeline([("pre",pre),("model",LogisticRegression(max_iter=1000,class_weight="balanced"))])
log_search=RandomizedSearchCV(log_pipe,{"model__C":[0.01,0.1,1,10]}, n_iter=4,cv=cv,scoring="roc_auc",random_state=42)
log_search.fit(X_train,y_train)

xgb_search=RandomizedSearchCV(xgb,{"model__max_depth":[3,5,7],"model__learning_rate":[0.05,0.1,0.2],"model__n_estimators":[100,200]}, n_iter=8,cv=cv,scoring="roc_auc",random_state=42)
xgb_search.fit(X_train,y_train)

rf_pipe=Pipeline([("pre",pre),("model",RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42))])
rf_pipe.fit(X_train,y_train)

# this code compare 3 models
models={"Logistic (Tuned)":log_search.best_estimator_,"Random Forest":rf_pipe,"XGBoost(Tuned)":xgb_search.best_estimator_}
results=[]
probs_dict={}
for name, m in models.items():
    prob=m.predict_proba(X_test)[:,1]
    probs_dict[name]=prob
    roc=roc_auc_score(y_test,prob)
    f1=f1_score(y_test,(prob>=0.5).astype(int))
    results.append([name,round(roc,3),round(f1,3)])

res_df=pd.DataFrame(results,columns=["Model","ROC-AUC","F1"])
print(res_df)

#  table
fig,ax=plt.subplots(figsize=(7,2))
ax.axis("off")
t=ax.table(cellText=res_df.values,colLabels=res_df.columns,loc="center",cellLoc="center")
t.scale(1,1.8)
plt.title("Model Comparison Table")
plt.tight_layout()
plt.savefig("task_1_second_half charts/1_comparison_table.png",dpi=200,bbox_inches="tight")
plt.close()

# ROC chart
plt.figure()
for name,prob in probs_dict.items():
    fpr,tpr, _ = roc_curve(y_test,prob)
    plt.plot(fpr,tpr,label=f"{name} ({roc_auc_score(y_test,prob):.3f})")
plt.plot([0,1],[0,1],"--",color='blue')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve- All 3 models")
plt.legend()
plt.tight_layout()
plt.savefig("task_1_second_half charts/2_roc_chart.png")
plt.close()

# threshold
best_name=res_df.loc[res_df["ROC-AUC"].idxmax(),"Model"]
best_model=models[best_name]
best_prob=probs_dict[best_name]
fpr,tpr,thresholds=roc_curve(y_test,best_prob)
idx=np.argmin(np.abs(tpr-0.75))
best_thresh=thresholds[idx]
print("Best:",best_name,"Threshold:",round(best_thresh,2))

plt.figure()
plt.plot(thresholds,tpr)
plt.axhline(0.75,color="green",linestyle="--")
plt.axvline(best_thresh,color="blue",linestyle="--")
plt.xlabel("Thresholds")
plt.ylabel("Recall")
plt.title(f"Threshold Choice- {best_name}")
plt.tight_layout()
plt.savefig("task_1_second_half charts/3_threshold.png")
plt.close()

# fearure importance
ohe=best_model.named_steps["pre"].named_transformers_["cat"]
cat_names=ohe.get_feature_names_out(cat_cols)
all_names=num_cols+list(cat_names)
feat_model=best_model.named_steps["model"]
if hasattr(feat_model,"feature_importances_"):
    importances=feat_model.feature_importances_
else:
    importances=abs(feat_model.coef_[0])

imp_df=pd.DataFrame({"feature":all_names,"importance":importances}).sort_values("importance",ascending=False).head(10)
print(imp_df)

plt.figure(figsize=(8,5))
plt.barh(imp_df["feature"][::-1],imp_df["importance"][::-1],color="orange")
plt.title(f"Top 10 Feature Importance- {best_name}")
plt.tight_layout()
plt.savefig("task_1_second_half charts/4_feature_importance.png")
plt.close()

print("Done")
