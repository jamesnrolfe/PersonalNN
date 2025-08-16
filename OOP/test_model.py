from OOP.network import Model, Layer

def relu(x: float) -> float:
    """ReLU activation function."""
    return max(0, x)

def main():
    # Create a model
    model = Model(name="Test Model")

    # Add layers to the model
    input_layer = Layer(num_neurons=3, activation_function=relu, name="Input Layer")
    hidden_layer = Layer(num_neurons=5, activation_function=relu, name="Hidden Layer")
    output_layer = Layer(num_neurons=2, activation_function=relu, name="Output Layer")

    model.add_layer(input_layer)
    model.add_layer(hidden_layer)
    model.add_layer(output_layer)

    # Connect layers
    hidden_layer.connect_to_previous_layer(input_layer)
    output_layer.connect_to_previous_layer(hidden_layer)

    # Compile the model
    model.compile()

    # Print the model summary
    model.summary()

    # Make a prediction
    inputs = [0.5, -0.2, 0.1]  # Example inputs
    outputs = model.predict(inputs)
    print(f"Model outputs: {outputs}")

if __name__ == "__main__":
    main()
# This code creates a simple neural network model with three layers, connects them, compiles the model, and makes a prediction.
# It also prints the model summary including the number of parameters.