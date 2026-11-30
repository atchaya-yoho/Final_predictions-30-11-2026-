import numpy as np

# 4 students marks in 3 subjects
marks = np.array([[70, 80, 90],
                  [60, 75, 85],
                  [88, 92, 79],
                  [55, 65, 70]])

print("Shape:",marks.shape)
print("Data Type:", marks.dtype)
print("Size:", marks.size)

# slicing
sub_slice = marks[:2, -1]
print("First 2 students last subject:", sub_slice)

# Average
stu_avg = np.mean(marks, axis=1)
sub_avg = np.mean(marks, axis=0)
print("Student averages:", np.round(stu_avg,2))
print("Student averages:", stu_avg)

# Broadcasting
grace = marks+5
print("After grace marks:\n", grace)

w = [0.3, 0.3, 0.4]
weighted=marks @ w
print("Weighted scores:", weighted)

arr=np.arange(12).reshape(3,4)
print("Reshaped 3x4:\n", arr)