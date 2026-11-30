def add(a,b):
    return a+b

def average(numbers):
    return sum(numbers)/len(numbers)

if __name__=="__main__":
    print("Testing math_tools directly")
    print("Add:", add(10, 20))
    print("Average:", average([10,20,30]))