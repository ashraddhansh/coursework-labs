import numpy as np
import pandas as pd
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.inference import VariableElimination

# Load dataset
heartDisease = pd.read_csv("heart.csv")
heartDisease = heartDisease.replace('?', np.nan)

print('Sample instances from the dataset:')
print(heartDisease.head())

print('\nAttributes and datatypes:')
print(heartDisease.dtypes)

# IMPORTANT: Convert all object-type columns to numeric
# (ca, thal contain string values and must be converted)
heartDisease['ca'] = pd.to_numeric(heartDisease['ca'], errors='coerce')
heartDisease['thal'] = pd.to_numeric(heartDisease['thal'], errors='coerce')

# Drop rows with missing converted values
heartDisease = heartDisease.dropna()

# Define the Bayesian model structure
model = DiscreteBayesianNetwork([
    ('age', 'heartdisease'),
    ('sex', 'heartdisease'),
    ('exang', 'heartdisease'),
    ('cp', 'heartdisease'),
    ('heartdisease', 'restecg'),
    ('heartdisease', 'chol')
])

print('\nLearning CPDs using Maximum Likelihood Estimation...')
model.fit(heartDisease, estimator=MaximumLikelihoodEstimator)

print('\nInferencing with Bayesian Network:')
HeartDisease_infer = VariableElimination(model)

# Queries
print('\n1. Probability of HeartDisease given evidence restecg=1')
q1 = HeartDisease_infer.query(variables=['heartdisease'], evidence={'restecg': 1})
print(q1)

print('\n2. Probability of HeartDisease given evidence cp=2')
q2 = HeartDisease_infer.query(variables=['heartdisease'], evidence={'cp': 2})
print(q2)
