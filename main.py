from utils.math_tools import add, average
import csv

print("Add:", add(10,20))
print("Average:", average([10,20,30]))

print("\n--- Names from names.txt ---")
with open("names.txt", "r")as f:
    for line in f:
        print(line.strip())

print("\n--- Students from students.csv ---")
with open("students.csv", "r")as f:
    reader = csv.DictReader(f)
    marks = []
    for row in reader:
        print(row)
        marks.append(int(row["marks"]))

print("\nAverage Marks:", average(marks))
print("Total Marks:", add(marks[0],marks[1]))

