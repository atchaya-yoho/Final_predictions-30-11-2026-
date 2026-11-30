import pandas as pd

f=open("customers.csv","w")
f.write("customer_id,name,city\n")
f.write("101,Arun,Chennai\n")
f.write("102,priya,Mumbai\n")
f.write("103,Rahul,Chennai\n")
f.write("105,Divya,Bangalore\n")
f.close()

orders=pd.read_csv("orders.csv")
cust=pd.read_csv("customers.csv")

# Inner join--> use this when we want only matching records that exist in both tables
# dropping any incomplete rows

m1=pd.merge(orders, cust, on="customer_id")
print("Inner join rows:",len(m1))
print(m1)

# Left join--> use this when we want to keep every record from the main left table
# And attach matching details from the right table where available
m2=pd.merge(cust,orders,on="customer_id",how="left")
for i, r in m2.iterrows():
    if pd.isna(r["order_id"]):
        print("No orders:",r["name"])


#Outer join--> Use this when we need to keep all records from both tables
# to spot missing links or unmatched data on either side
m3=pd.merge(orders,cust,on="customer_id",how="outer") 
for i, r in m3.iterrows():
    if pd.isna(r["name"]):
        print("Order without customer: customer_id",int(r["customer_id"]))

jan=orders.iloc[:3]
feb=orders.iloc[3:]

jan.to_csv("jan.csv",index=False)
feb.to_csv("feb.csv",index=False)

d1=pd.read_csv("jan.csv")
d2=pd.read_csv("feb.csv")

all_data=pd.concat([d1,d2])
ans=all_data.groupby("customer_id").agg(
    total=("amount","sum"),
    orders=("order_id","count")
)

print(ans)


