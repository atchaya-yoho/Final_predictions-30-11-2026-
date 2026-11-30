import pandas as pd

data="""order_id,customer_id,amount
1,101,500
2,102,
3,101,700
3,101,700
4,103,300
5,104,900"""

with open("orders.csv","w") as f:
    f.write(data)

df=pd.read_csv("orders.  ")

missing_amt=df.isna().sum()["amount"]
dup_count=df.duplicated().sum()
print("Missing:amount",missing_amt, "| Duplicates:",dup_count)

df=df.drop_duplicates()

med_val=df["amount"].median()
print("Median used:", med_val)

df["amount"]=df["amount"].fillna(med_val)

df["amount"]=pd.to_numeric(df["amount"]).astype(int)
df["order_id"]=df["order_id"].astype(str)

res=df.groupby("customer_id").agg(
    total=("amount","sum"),
    orders=("order_id","count")
)

print(res)