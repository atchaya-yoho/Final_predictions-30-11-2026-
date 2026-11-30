# data and EDA -telco customer churn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split

os.makedirs("task_1_5charts",exist_ok=True) 

df= pd.read_csv("Telco-Customer-Churn.csv")

# size
print("Data loaded successfully")
print("Shape:",df.shape)
print("Size:",df.size)
plt.bar(["Rows","Columns"],[df.shape[0],df.shape[1]])
plt.title("Shape-Rows and Columns")
plt.savefig("task_1_5charts/1_shape_size.png")
plt.close()

# data type
print(df.dtypes)
plt.figure()
df.dtypes.value_counts().plot(kind="bar")
plt.title("Data types count")
plt.tight_layout()
plt.savefig("task_1_5charts/2_dtypes.png")
plt.close()


print(df.head())
df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
print("Missing values:")
print(df.isnull().sum())

# missing values
plt.figure(figsize=(8,4))
df.isnull().sum()[df.isnull().sum()>0].plot(kind="bar",color="orange")
plt.title("Missing Values")
plt.tight_layout()
plt.savefig("task_1_5charts/3_missing.png")
plt.close()

print("Missing after converting TotalCharges:")
print(df.isnull().sum())
print("Duplicates:",df.duplicated().sum())

# duplicates
dups=df.duplicated().sum()
plt.figure()
plt.bar(["Unique","Duplicates"],[len(df)-dups,dups],color=["green","orange"])
plt.title("Duplicates Check")
plt.savefig("task_1_5charts/4_duplicates.png")
plt.close()

# class balance
print(df["Churn"].value_counts())
plt.figure()
df["Churn"].value_counts().plot(kind="bar",color=["skyblue","orange"])
plt.title("Class Balance-Churn")
plt.savefig("task_1_5charts/5_class_balance.png")
plt.close()

# churn yes/no to 1/0
df["Churn"]=df["Churn"].map({"Yes":1,"No":0})

# this code saves the EDA summary as image
summary_data=[
    ["Total rows",df.shape[0]],
    ["Total columns",df.shape[1]],
    ["Duplicates",int(df.duplicated().sum())],
    ["Missing in totalcharges",int(df["TotalCharges"].isnull().sum())],
    ["Stayed (churn=0)",int((df["Churn"]==0).sum())],
    ["Left (churn=1)",int((df["Churn"]==1).sum())],
    ["Churn %",f"{df['Churn'].mean()*100:.1f}"]
]

fig,ax=plt.subplots(figsize=(8, 3.5))
ax.axis("off")
table=ax.table(cellText=summary_data,
               colLabels=["EDA Check","Value"],
               loc="center",cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1,1.8)
plt.title("EDA Summary- Telco churn data")
plt.savefig("task_1_5charts/eda_summary.png", dpi=200,bbox_inches="tight")
plt.close()
print("eda_summary.png saved")

# EDA -5 charts
sns.set_style("whitegrid")

# chart 1- this code checks how many left vs stayed
plt.figure(figsize=(7,4))
sns.countplot(x="Churn",data=df,palette="Set2")
plt.title("Chart 1: How many customers churned?")
plt.xlabel("Churn (0=Stayed, 1=Left)")
plt.ylabel("Number of customers")
plt.savefig("task_1_5charts/chart1_churn_count.png",dpi=200,bbox_inches="tight")
plt.close()

# chart 2- this code checks the new customers leave more?
plt.figure(figsize=(7,4))
sns.histplot(data=df,x="tenure",hue="Churn",bins=30,multiple="stack")
plt.title("Chart 2: Tenure vs Churn")
plt.xlabel("Tenure (months)")
plt.ylabel("Customers")
plt.savefig("task_1_5charts/chart2_tenure_vs_churn.png",dpi=200,bbox_inches="tight")
plt.close()

# chart 3- this code checks month to month people leave more?
plt.figure(figsize=(7,4))
sns.countplot(x="Contract",hue="Churn",data=df,palette="Set1")
plt.title("Chart 3:Contract type vs Churn")
plt.xlabel("Contract")
plt.ylabel("Customers")
plt.savefig("task_1_5charts/chart3_contract_vs_churn.png",dpi=200,bbox_inches="tight")
plt.close()

# chart 4- it checks high bill customers leave more
plt.figure(figsize=(7,4))
sns.boxplot(x="Churn",y="MonthlyCharges",data=df,palette="Set3")
plt.title("Chart 4: Monthly charges vs Churn")
plt.xlabel("Churn (0=Stayed,1=Left)")
plt.ylabel("Monthly charges")
plt.savefig("task_1_5charts/chart4_monthlycharges_vs_churn.png",dpi=200,bbox_inches="tight")
plt.close()

# chart 5-fiber optic customers leave more 
plt.figure(figsize=(7,4))
sns.countplot(x="InternetService", hue="Churn", data=df,palette="pastel")
plt.title("Chart 5: Internet service vs Churn")
plt.xlabel("Internet service")
plt.ylabel("Customers")
plt.savefig("task_1_5charts/chart5_internet_vs_churn.png",dpi=200,bbox_inches="tight")
plt.close()

# ------ hold out 20% test set ------
# splitting now,will not touch test till last step
train_df,test_df=train_test_split(df,test_size=0.2,random_state=42,stratify=df["Churn"])

print("Train shape:",train_df.shape)
print("Test shape:",test_df.shape)
print("Train churn %:",train_df["Churn"].mean()*100)
print("Test churn %:",test_df["Churn"].mean()*100)

# this code saving split info as image
split_data=[
    ["Train",train_df.shape[0],f"{train_df["Churn"].mean()*100:.1f}%"],
    ["Test",test_df.shape[0],f"{test_df["Churn"].mean()*100:.1f}%"]
]
fig.ax=plt.subplots(figsize=(8, 2.5))
ax.axis=ax.table(cellText=split_data,
                 colLabels=["Set","Rows","Churn %"],
                 loc="center",cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1,1.8)
plt.title("Train-Test split(80% - 20%)")
plt.savefig("task_1_5charts/train_test_split.png",dpi=200,bbox_inches="tight")
plt.close()
print("train_test_split.png saved")

train_df.to_csv("train.csv",index=False)
test_df.to_csv("test.csv",index=False)
print("Train and test saved separately")


