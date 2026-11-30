import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.metrics import mean_squared_error

data=load_diabetes()
X=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target

# split data 80/20
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

lr=LinearRegression()
lr.fit(X_train,y_train)

# top 5 big coefficients
coef=pd.Series(lr.coef_,index=X.columns)
print("Top 5 largest coefficients-Linear")
print(coef.abs().sort_values(ascending=False).head(5))

# train ridge 
ridge=Ridge(alpha=1.0)
ridge.fit(X_train,y_train)

# train lasso
lasso=Lasso(alpha=0.1)
lasso.fit(X_train,y_train)

def get_rmse(model):
    pred=model.predict(X_test)
    return np.sqrt(mean_squared_error(y_test, pred))

print("Linear RMSE:", get_rmse(lr))
print("Ridge RMSE:", get_rmse(ridge))
print("Lasso RMSE:", get_rmse(lasso))

# count how many lasso coefficients are zero
zero_count=np.sum(lasso.coef_==0)
print("Lasso zero coefficients:",zero_count)
print("Lasso coefficients:")
print(pd.Series(lasso.coef_,index=X.columns))

# In my output,3 coefficients became zero
# Lasso only keeps the useful features.If a feature is not helping,lasso makes it zero.
# It is like removing that feature.so the model becomes simple.
# Ridge does not do this.It only makes values small

# -----How to intrepret a coefficient-----
# 1.If one feature increases by 1, target will change by this much
# 2.+ve value means target will increase.-ve value means target will decrease
# 3.Big values means more effect.Zero means no effect
