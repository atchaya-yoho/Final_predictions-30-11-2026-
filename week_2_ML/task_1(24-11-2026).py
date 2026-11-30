# using breast cancer dataset

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data=load_breast_cancer()
X=data.data
y=data.target

print("shape:",X.shape)
print("0 count:", list(y).count(0))
print("1 count:", list(y).count(1))

# first split 60% and rest 40% kept aside
X_train,X_temp,y_train,y_temp=train_test_split(X,y,test_size=0.4,random_state=42)

# now that 40% we split again into val and test
X_val,X_test,y_val,y_test=train_test_split(X_temp,y_temp,test_size=0.5,random_state=42)

print("train size:", X_train.shape)
print("val size:", X_val.shape)
print("test size:", X_test.shape)

# depths to try
depths=[1,3,5,10,None]
train_list=[]
val_list=[]

for d in depths:
    m=DecisionTreeClassifier(max_depth=d,random_state=42)
    m.fit(X_train, y_train)

    tr =accuracy_score(y_train,m.predict(X_train))
    va =accuracy_score(y_val,m.predict(X_val))

    train_list.append(tr)
    val_list.append(va)
    print("depth",d,"train",round(tr,4),"val",round(va,4))

print("\nDepth|Train|Val")
for i in range(len(depths)):
    print(depths[i], "|", round(train_list[i],4), "|", round(val_list[i],4))

best_i=0
for i in range(len(val_list)):
    if val_list[i]>val_list[best_i]:
        best_i=i

best_depth=depths[best_i]
print("\nbest depth from val is:", best_depth)

# plot graph and None has no number so using 12 for plot
x_vals=[1,3,5,10,12]
plt.plot(x_vals,train_list,marker="o",label="train")
plt.plot(x_vals,val_list,marker="s",label="val")
plt.xlabel("max_depth")
plt.ylabel("accuracy")
plt.title("depth vs accuracy")
plt.legend()
plt.grid(True)
plt.show()

# test only one time using best depth
final=DecisionTreeClassifier(max_depth=best_depth, random_state=42)
final.fit(X_train,y_train)
print("test accuracy for best depth:", accuracy_score(y_test, final.predict(X_test)))


# ----------Why separate test set is needed----------
# 1.Model already saw train data,so score on train data is always high
# 2.Test data is totally new, model never saw it before
# 3.so test score only shows how model will work in real life
