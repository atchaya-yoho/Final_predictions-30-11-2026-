import pandas as pd
import matplotlib.pyplot as plt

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

# Bar chart
avg_sal=df.groupby("department")["salary"].mean()

plt.figure()
bars=plt.bar(avg_sal.index,avg_sal.values,color="skyblue")
plt.title("Average Salary per Department")
plt.xlabel("Department")
plt.ylabel("Average Salary")

plt.bar_label(bars, fmt="%.0f")

plt.savefig("bar_chart.png")
plt.show()

# Histogram
plt.figure()
plt.hist(df["salary"],bins=5,color="lightgreen",edgecolor="black")
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Frequency")

plt.savefig("histogram.png")
plt.show()

# Scatter plot
plt.figure()
depts=df["department"].unique()

for d in depts:
    sub=df[df["department"]==d]
    plt.scatter(sub["id"],sub["salary"], label=d)

plt.title("Employee ID vs Salary")
plt.xlabel("Employee ID")
plt.ylabel("Salary")
plt.legend()
plt.savefig("scatter_plot.png")
plt.show()

# Line chart
months=["Jan","Feb","Mar","Apr","May","Jun"]
sales=[12, 15, 14, 18, 22, 25]

plt.figure()
plt.plot(months,sales,marker="o",color="orange")
plt.title("Monthly Sales (Jan to Jun)")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.savefig("line_chart.png")
plt.show()

print("All 4 charts saved successfully.")
