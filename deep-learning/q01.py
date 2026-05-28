import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def neuron_output(inputs, weights, bias):
    # weighted sum
    total = 0
    for i in range(len(inputs)):
        total += inputs[i] * weights[i]
    total += bias
    
    return sigmoid(total)

inputs = [0.5, 0.3, 0.2]
weights = [0.4, 0.7, 0.1]
bias = 0.2

output = neuron_output(inputs, weights, bias)
print("Neuron Output:", output)
