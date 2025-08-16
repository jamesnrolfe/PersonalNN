from OOP.network import Model, Layer
import numpy as np

def sigmoid(x: float) -> float:
    """Sigmoid activation function."""
    return 1 / (1 + np.exp(-x))

def relu(x: float) -> float:
    """ReLU activation function."""
    return max(0, x)

def test_xor_learning():
    # Create a model
    model = Model(name="XOR Model")

    # Add layers to the model
    input_layer = Layer(num_neurons=2, activation_function=sigmoid, name="Input Layer")
    hidden_layer_1 = Layer(num_neurons=4, activation_function=relu, name="Hidden Layer")
    hidden_layer_2 = Layer(num_neurons=10, activation_function=relu, name="Hidden Layer 2")
    hidden_layer_3 = Layer(num_neurons=4, activation_function=relu, name="Hidden Layer 3")
    output_layer = Layer(num_neurons=1, activation_function=sigmoid, name="Output Layer")

    model.add_layer(input_layer)
    model.add_layer(hidden_layer_1)
    model.add_layer(hidden_layer_2)
    model.add_layer(hidden_layer_3)
    model.add_layer(output_layer)

    # Connect layers
    hidden_layer_1.connect_to_previous_layer(input_layer)
    hidden_layer_2.connect_to_previous_layer(hidden_layer_1)
    hidden_layer_3.connect_to_previous_layer(hidden_layer_2)
    output_layer.connect_to_previous_layer(hidden_layer_3)
    # Compile the model
    model.compile()

    # Print the model summary
    model.summary()

    # Training data for XOR problem
    training_data = [
        ([0.0, 0.0], [0.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0]),
        ([1.0, 1.0], [0.0])
    ]

    print("\n=== Before Training ===")
    for inputs, targets in training_data:
        prediction = model.predict(inputs)
        print(f"Input: {inputs} -> Predicted: {prediction[0]:.4f}, Target: {targets[0]}")
    
    # Train the model
    print("\n=== Training ===")
    model.train(training_data, epochs=1000, learning_rate=0.1)
    
    print("\n=== After Training ===")
    for inputs, targets in training_data:
        prediction = model.predict(inputs)
        error = abs(prediction[0] - targets[0])
        print(f"Input: {inputs} -> Predicted: {prediction[0]:.4f}, Target: {targets[0]}, Error: {error:.4f}")

if __name__ == "__main__":
    test_xor_learning()
# This code creates a simple neural network model with three layers, connects them, compiles the model, and trains it on the XOR problem.
# It also prints the model summary including the number of parameters and the predictions before and after training.