import pandas as pd
import numpy as np

data="""id,name,department,salary,city
1,Arun,Sales,30000,Chennai
2,Priya,HR,45000,Chennai
3,Rahul,IT,60000,Bangalore
4,Divya,IT,75000,Chennai
5,Karthik,Finance,90000,Mumbai
6,Meena,Sales,52000,Bangalore
7,Suresh,IT,68000,Chennai
8,Anitha,HR,48000,Mumbai"""

with open("employees.csv","w")as f:
    f.write(data)

df=pd.read_csv("employees.csv")

# It shows the first 5 rows of the table
# Gives the summary of the dataframe, including total number of rows,column data types and non-null counts
# shows statistical values like count,mean,min and max for numerical columns
print(df.head())
df.info()
print(df.describe())

print(df["name"])
print(df[["name","salary"]])

chennai=df.loc[df["city"]=="Chennai","name"]
print("Chennai:",", ".join(chennai))

print(df.iloc[0:3,1:3])

high_sal=df[df["salary"]>50000]
print("Salary above 50000:",len(high_sal),"employees")

it_emp=df[df["department"]=="IT"]
print("IT department:",", ".join(it_emp["name"]))
print("IT count:",len(it_emp))

arr=np.arange(24).reshape(2,3,4)
for i in range(2):
    print(f"Slice {i} shape:", arr[i].shape)


