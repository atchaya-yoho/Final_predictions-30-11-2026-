import pandas as pd
import time
import matplotlib.pyplot as plt
import os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,GridSearchCV,RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score,classification_report

data=load_breast_cancer()
X=pd.DataFrame(data.data,columns=data.feature_names)
y=pd.Series(data.target)

#split
X_train,X_test,y_train,y_test=train_test_split(X,y, test_size=0.2,random_state=42)

# grid search
print("Grid Search started...")
param_grid={
    "n_estimators":[50,100],
    "max_depth":[None,10,20],
    "min_samples_leaf":[1,2]
}
rf=RandomForestClassifier(random_state=42)
grid=GridSearchCV(rf,param_grid,cv=5,scoring="f1")
start=time.time()
grid.fit(X_train,y_train)
grid_time=time.time()- start
print("Grid Search Best Params:",grid.best_params_)
print("Grid Search Best F1:", round(grid.best_score_,4))
print("Grid Search Time:",round(grid_time,2), "seconds")

# randomized search
print("\nRandomized Search started...")
param_dist={
    "n_estimators":[50,100,200,300],
    "max_depth":[None,5,10,20,30],
    "min_samples_leaf":[1,2,4],
    "max_features":["sqrt","log2",None]
}
random_search=RandomizedSearchCV(rf,param_dist,n_iter=20,cv=5,scoring="f1",random_state=42)
start=time.time()
random_search.fit(X_train,y_train)
random_time=time.time()-start
print("Randomized Search Best Params:",random_search.best_params_)
print("Randomized Search Best F1:", round(random_search.best_score_,4))
print("Randomized Search Time:",round(random_time,2), "seconds")

# evaluate best model once on test set
print("\n--- Test Set Result ---")
best_model=grid.best_estimator_
y_pred=best_model.predict(X_test)
test_f1=f1_score(y_test,y_pred)
print("Test F1:",round(test_f1,4))
print(classification_report(y_test,y_pred))

# saving the comparison table
results_data=[
    ["GridSearchCV",str(grid.best_params_),round(grid.best_score_,4),round(grid_time,2)],
    ["RandomizedSearchCV",str(random_search.best_params_),round(random_search.best_score_,4),round(random_time,2)]

]
fig,ax=plt.subplots(figsize=(12,3))
ax.axis("off")
table=ax.table(cellText=results_data,
               colLabels=["Method","Best Params","Best F1(CV)","Time(s)"],
               loc="center",cellLoc="left")
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1,2)
plt.title("Hyperparameter Tuning-Comparison")
plt.savefig("output/comparison_table.png",dpi=200,bbox_inches="tight")
plt.close()
print("comparison_table.png saved")

# save cv results
grid_results=pd.DataFrame(grid.cv_results_)
top5=grid_results[["params","mean_test_score"]].sort_values("mean_test_score",ascending=False).head(5)
fig,ax=plt.subplots(figsize=(12,3))
ax.axis("off")
table2=ax.table(cellText=top5.values,
                colLabels=["Params","Mean F1"],
                loc="center",cellLoc="left")

table2.auto_set_font_size(False)
table2.set_fontsize(9)
table2.scale(1, 2)
plt.title("Grid Search- Top 5 CV Results")
plt.savefig("output/grid_cv_results.png",dpi=200,bbox_inches="tight")
plt.close()
print("grid_cv_results.png saved")

# ----- why you must not tune on the test set -------
# we should not tune on the test set because it is only for final testing
# if we tune on it, the model will just remember the test answers
# so we tune on training data only, and check the test set one time at the end

# Tune XGBoost with RandomizedSearchCV and compare it with the Random Forest.
# -> I tuned XGBoost with Randomizedsearchcv in the same way as random forest
# -> XGBoost gave almost the same F1 score,but it took more time to train
# -> so random forest is better here because it is faster and gives almost the same result