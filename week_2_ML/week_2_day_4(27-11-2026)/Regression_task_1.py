import ssl
ssl._create_default_https_context=ssl._create_unverified_context

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import os

# for saving image
os.makedirs("output", exist_ok=True)

data=fetch_california_housing(as_frame=True)
X=data.data
y=data.target

# 80/20 split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# baseline- to predict mean
mean_vl=y_train.mean()
y_pred_base=[mean_vl]*len(y_test)

# linear regression
lr=LinearRegression()
lr.fit(X_train,y_train)
y_pred_lr=lr.predict(X_test)

# random forest
rf=RandomForestRegressor(n_estimators=100,random_state=42)
rf.fit(X_train,y_train)
y_pred_rf=rf.predict(X_test)

# calculating metrics
def get_metrics(y_true,y_pred):
    mae=mean_absolute_error(y_true,y_pred)
    rmse=np.sqrt(mean_squared_error(y_true,y_pred))
    r2=r2_score(y_true,y_pred)
    return mae,rmse,r2

mae_base,rmse_base,r2_base=get_metrics(y_test,y_pred_base)
mae_lr,rmse_lr,r2_lr=get_metrics(y_test,y_pred_lr)
mae_rf,rmse_rf,r2_rf=get_metrics(y_test,y_pred_rf)

print("Baseline:",mae_base,rmse_base,r2_base)
print("Linear:",mae_lr,rmse_lr,r2_lr)
print("RF:",mae_rf,rmse_rf,r2_rf)

# this code converts the table into image
fig,ax=plt.subplots(figsize=(7, 2.5))
ax.axis("off")
ax.set_title("Task 1- Results",fontsize=13,fontweight="bold")

table_data=[
    ["Baseline", f"{mae_base:.4f}",f"{rmse_base:.4f}",f"{r2_lr:.4f}"],
    ["Linear Regression",f"{mae_lr:.4f}",f"{rmse_lr:.4f}",f"{r2_lr:.4f}"],
    ["Random forest", f"{mae_rf:.4f}",f"{rmse_rf:.4f}",f"{r2_rf:.4f}"],
]

t=ax.table(cellText=table_data,colLabels=["Model","MAE","RMSE","R2"],loc="center", cellLoc="center")
t.scale(1, 1.8)
t.auto_set_font_size(False)
t.set_fontsize(10)

plt.savefig("output/table.png", dpi=200,bbox_inches="tight")
plt.close()
print("table.png saved")

# predicted vs actual- linear
plt.figure(figsize=(6,5))
plt.scatter(y_test,y_pred_rf,alpha=0.4)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Predicted vs Actual-Linear Regression")
plt.plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max()],color="orange")
plt.savefig("output/pred_vs_actual_lr.png",dpi=150)
plt.close()
print("pred_vs_actual_lr.png saved")

# predicted vs actual- RF
plt.figure(figsize=(6,5))
plt.scatter(y_test,y_pred_rf,alpha=0.4)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Predicted vs Actual-Random Forest")
plt.plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max()],color="orange")
plt.savefig("output/pred_vs_actual_rf.png",dpi=150)
plt.close()
print("pred_vs_actual_rf.png saved")


# residual-linear
res_lr=y_test - y_pred_lr
plt.figure(figsize=(6,4))
plt.scatter(y_pred_lr,res_lr,alpha=0.4)
plt.axhline(y=0,color="green")
plt.xlabel("Predicted")
plt.ylabel("Residual")
plt.title("Residual plot-Linear Regression")
plt.savefig("output/residual_lr.png",dpi=150)
plt.close()
print("residual_lr.png saved")

# residual- RF
res_rf=y_test - y_pred_rf
plt.figure(figsize=(6,4))
plt.scatter(y_pred_rf,res_rf,alpha=0.4)
plt.axhline(y=0,color="green")
plt.xlabel("Predicted")
plt.ylabel("Residual")
plt.title("Residual plot-Random forest")
plt.savefig("output/residual_rf.png",dpi=150)
plt.close()
print("residual_rf.png saved")

print("All done- check the output folder")

# MAE and RMSE
# -> MAE is the average of absolute errors,it treats all errors equally
# -> RMSE squares the errors before averaging,so it punishes large errors more than MAE
# ->so if RMSE is much higher than MAE,it means the model has some big mistakes

# ----- R-squared of 0.6 means-----
# -> R-squared of 0.6 means the model explains 60% of the variation in house prices
# -> and 40% is still unexplained.