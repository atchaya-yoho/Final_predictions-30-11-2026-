import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import accuracy_score

data=load_wine()
X=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)

# gini vs entropy
for c in["gini","entropy"]:
    m=DecisionTreeClassifier(criterion=c,random_state=42)
    m.fit(X_train,y_train)
    print(c,accuracy_score(y_test,m.predict(X_test)))

# tuning
best_acc=0
best=None
for d in [2,3,4,5,6,None]:
    for leaf in [1,2,5,10]:
        m=DecisionTreeClassifier(max_depth=d,min_samples_leaf=leaf,random_state=42)
        m.fit(X_train,y_train)
        acc=accuracy_score(y_test,m.predict(X_test))
        print(d,leaf,acc)
        if acc>best_acc:
            best_acc=acc
            best=(d,leaf)
print("Best:",best,best_acc)

# plot tree depth=3
m3=DecisionTreeClassifier(max_depth=3,random_state=42)
m3.fit(X_train,y_train)
plt.figure(figsize=(18,10))
plot_tree(m3,feature_names=data.feature_names,class_names=data.target_names,filled=True,rounded=True)
plt.savefig("tree.png")
plt.show()

# ------- first two splits -------
# 1. first,it checks color_intensity<=3.82. less means left side,more means right side
# 2. Next,left side checks proline<=1010,right side checks flavanoids<=1.4


# feature importance
m4=DecisionTreeClassifier(random_state=42)
m4.fit(X_train,y_train)
imp=pd.DataFrame({"feature":X.columns,"importance":m4.feature_importances_})
imp=imp.sort_values("importance",ascending=False)
print(imp.head(5))

# table image
top5=imp.head(5)
fig,ax=plt.subplots()
ax.axis("off")

data2=[["Feature","Importance"]]
for i in range(len(top5)):
    data2.append([top5.iloc[i,0],round(top5.iloc[i,1],3)])

t=ax.table(cellText=data2,loc="center")
t.set_fontsize(11)
t.scale(1,1.8)

plt.savefig("feature_importance.png")
plt.show()

# ------ Gini impurity ------
# 1.Gini tells how mixed the group is
# 2.same class means gini is 0,mixed means gini is high
# 3.Tree picks the split with lowest gini