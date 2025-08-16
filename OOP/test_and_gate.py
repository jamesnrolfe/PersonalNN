#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from network.model import Model
from network.layer import Layer

def sigmoid(x):
    """Sigmoid activation function."""
    import math
    return 1 / (1 + math.exp(-x))

def test_and_gate():
    """Test AND gate without hidden layer"""
    
    # Training data for AND gate
    # AND: 0,0->0, 0,1->0, 1,0->0, 1,1->1
    training_data = [
        ([0.0, 0.0], [0.0]),
        ([0.0, 1.0], [0.0]),
        ([1.0, 0.0], [0.0]),
        ([1.0, 1.0], [1.0])
    ]
    
    # Create model: 2 inputs -> 2 hidden -> 1 output
    model = Model(name="AND Gate with Hidden Layer")
    
    input_layer = Layer(2, activation_function=sigmoid, name="Input Layer")
    hidden_layer_1 = Layer(4, activation_function=sigmoid, name="Hidden Layer")
    hidden_layer_2 = Layer(4, activation_function=sigmoid, name="Hidden Layer 2")
    output_layer = Layer(1, activation_function=sigmoid, name="Output Layer")
    
    model.add_layer(input_layer)
    model.add_layer(hidden_layer_1)
    model.add_layer(hidden_layer_2)
    model.add_layer(output_layer)
    
    # Connect layers
    hidden_layer_1.connect_to_previous_layer(input_layer)
    hidden_layer_2.connect_to_previous_layer(hidden_layer_1)
    output_layer.connect_to_previous_layer(hidden_layer_2)
    
    # Compile model
    model.compile()
    model.summary()
    
    print("\n=== Before Training ===")
    for inputs, targets in training_data:
        prediction = model.predict(inputs)
        print(f"Input: {inputs} -> Predicted: {prediction[0]:.4f}, Target: {targets[0]}")
    
    print("\n=== Training ===")
    # Use what we learned: more epochs and good learning rate
    model.train(training_data, epochs=1000, learning_rate=1.0)
    
    print("\n=== After Training ===")
    for inputs, targets in training_data:
        prediction = model.predict(inputs)
        error = abs(prediction[0] - targets[0])
        print(f"Input: {inputs} -> Predicted: {prediction[0]:.4f}, Target: {targets[0]}, Error: {error:.4f}")

if __name__ == "__main__":
    test_and_gate()
