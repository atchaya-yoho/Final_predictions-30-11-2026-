import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.metrics import accuracy_score

data=load_wine()
X=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)

# single tree
tree=DecisionTreeClassifier(random_state=42)
tree.fit(X_train,y_train)
tree_acc=tree.score(X_test,y_test)
print("Single tree test accuracy:", round(tree_acc,3))

# random forest-200 trees
rf=RandomForestClassifier(n_estimators=200,oob_score=True,random_state=42)
rf.fit(X_train,y_train)
rf_acc=accuracy_score(y_test, rf.predict(X_test))
print("Random forest test accuracy:",rf_acc)
print("OOB score:",rf.oob_score_)

# compare
print("Single tree:", tree_acc, "|Random forest:", rf_acc, "|OOB:", rf.oob_score_)

# try n_estimators
accs=[]
for n in [10,50,100,300]:
    m=RandomForestClassifier(n_estimators=n,random_state=42)
    m.fit(X_train,y_train)
    a=accuracy_score(y_test,m.predict(X_test))
    accs.append(a)
    print(n,a)

plt.figure()
plt.plot([10,50,100,300],accs,marker="o")
plt.xlabel("n_estimators")
plt.ylabel("accuracy")
plt.title("n_estimators vs accuracy")
plt.savefig("rf_n_estimators.png")
plt.show()

# feature importance bar chart
imp=pd.DataFrame({"feature": X.columns,"importance":rf.feature_importances_})
imp=imp.sort_values("importance", ascending=False)
print(imp)

plt.figure(figsize=(10,5))
plt.bar(imp["feature"],imp["importance"])
plt.xticks(rotation=45,ha="right")
plt.title("Random Forest Feature Importances")
plt.tight_layout()
plt.savefig("rf_importance.png")
plt.show()

#  this my output values
labels=["Single tree","Random forest","OOB score"]
values=[0.962,1.0,0.967]

plt.figure(figsize=(8,3))
plt.axis("off")

plt.text(0.05,0.80, "Single tree test accuracy:0.962", fontsize=13,family="monospace")
plt.text(0.05,0.50, "Random forest test accuracy:1.0", fontsize=13,family="monospace")
plt.text(0.05,0.20, "OOB score:0.967", fontsize=13,family="monospace")
plt.savefig("my_output.png")
print("image saved")

# ------ Bagging ------
# ->Bagging makes many random samples from full data,trains one tree per sample,and takes majority vote
# ->single tree memorizes noise and overfits
# ->Forest has different trees,so mistakes cancel out and it overfits less

# -------- Randomforestclassifier vs ExtraTreesClassifier --------
# 1.Random forest checks all options and finds the best split
# 2.ExtraTrees picks the split randomly,it does not check
# 3.so ExtraTrees trains a little faster
# 4.Random forest is a little more stable
