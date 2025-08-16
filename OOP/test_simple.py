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

def test_copy_input():
    """Test if network can learn to copy its input"""
    
    # Training data: output should equal input
    training_data = [
        ([0.0], [0.0]),
        ([1.0], [1.0]),
        ([0.5], [0.5]),
        ([0.8], [0.8])
    ]
    
    # Create the simplest possible model: 1 input -> 1 output (no hidden layer)
    model = Model(name="Copy Input Model")
    
    input_layer = Layer(1, activation_function=sigmoid, name="Input Layer")
    output_layer = Layer(1, activation_function=sigmoid, name="Output Layer")
    
    model.add_layer(input_layer)
    model.add_layer(output_layer)
    
    # Connect layers
    output_layer.connect_to_previous_layer(input_layer)
    
    # Compile model
    model.compile()
    model.summary()
    
    print("\n=== Before Training ===")
    for inputs, targets in training_data:
        prediction = model.predict(inputs)
        print(f"Input: {inputs[0]:.1f} -> Predicted: {prediction[0]:.4f}, Target: {targets[0]:.1f}")
    
    print("\n=== Training ===")
    # Train with more epochs to see if it can learn
    model.train(training_data, epochs=100, learning_rate=1.0)
    
    print("\n=== After Training ===")
    for inputs, targets in training_data:
        prediction = model.predict(inputs)
        error = abs(prediction[0] - targets[0])
        print(f"Input: {inputs[0]:.1f} -> Predicted: {prediction[0]:.4f}, Target: {targets[0]:.1f}, Error: {error:.4f}")

if __name__ == "__main__":
    test_copy_input()
