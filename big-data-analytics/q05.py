from pyspark import SparkContext

# Initialize Spark Context
sc = SparkContext("local[*]", "RDD Operations")

# Create RDDs

# Employee data (id, name)
employees = [
    (1, "Alice"),
    (2, "Bob"),
    (3, "Charlie"),
    (4, "David")
]

# Salary data (id, salary)
salaries = [
    (1, 50000),
    (2, 60000),
    (3, 55000),
    (4, 70000)
]

emp_rdd = sc.parallelize(employees)
sal_rdd = sc.parallelize(salaries)

# Filter Operation

# Filter employees with id > 2
filtered_rdd = emp_rdd.filter(lambda x: x[0] > 2)

# Join Operation

# Join employee with salary
joined_rdd = emp_rdd.join(sal_rdd)

# GroupByKey Operation

# Sample department data (dept, employee)
dept_data = [
    ("HR", "Alice"),
    ("IT", "Bob"),
    ("HR", "Charlie"),
    ("IT", "David"),
    ("HR", "Eve")
]

dept_rdd = sc.parallelize(dept_data)

grouped_rdd = dept_rdd.groupByKey()

# Aggregation (ReduceByKey)

# Department salary data
dept_salary = [
    ("HR", 40000),
    ("IT", 60000),
    ("HR", 45000),
    ("IT", 70000),
    ("HR", 50000)
]

dept_sal_rdd = sc.parallelize(dept_salary)

agg_rdd = dept_sal_rdd.reduceByKey(lambda a, b: a + b)

# Actions

print("Filtered Employees:", filtered_rdd.collect())

print("Joined RDD (Employee + Salary):", joined_rdd.collect())

print("Grouped by Department:", [(k, list(v)) for k, v in grouped_rdd.collect()])

print("Aggregated Salary by Dept:", agg_rdd.collect())

# Stop Spark Context
sc.stop()
