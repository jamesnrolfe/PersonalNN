import numpy as np
from typing import Callable, Optional

from .edge import Edge

class Neuron:
    def __init__(self, activation_function: Optional[Callable] = None):
        """Initialize a Neuron instance.

        Args:
            activation_function (Optional[Callable], optional): The activation function to use. Defaults to None. If None, a default sigmoid function will be used.
        """
        self.activation_function = activation_function
        self.value = 0.0
        self.inputs = []
        self.edges = []
        # Add bias to the neuron itself
        import random
        self.bias = random.uniform(-1.0, 1.0)

    def _sigmoid(self, x: float) -> float:
        """Default sigmoid activation function."""
        return 1 / (1 + (np.e ** -x))

    def add_edge(self, edge: Edge):
        self.edges.append(edge)

    def calculate_output(self, inputs: list[float]) -> float:
        """Calculate the output of the neuron.

        Args:
            inputs (list[float]): The inputs to the neuron.

        Returns:
            float: The output of the neuron.
        """

        #* first we need to take in the inputs to the neuron
        self.inputs = inputs

        #* then we calculate the weighted sum of the inputs
        # this is done by multiplying each input by its corresponding edge weight and adding the neuron's single bias
        weighted_sum = sum(edge.weight * input_value for edge, input_value in zip(self.edges, inputs)) + self.bias
        self.last_weighted_sum = weighted_sum  # Store the last weighted sum for debugging or further processing
        #* finally we apply the activation function to the weighted sum
        # if no activation function is provided, we use the default sigmoid function
        self.value = self.activation_function(weighted_sum) if self.activation_function else self._sigmoid(weighted_sum)
        return self.value
    
    def calculate_gradient(self, target: float):
        """Calculate the gradient of the neuron output with respect to the input. Updates the edges with the gradient.

        Args:
            target (float): The target output value.

        Returns:
            float: The calculated gradient.
        """
        if self.activation_function:

            if self.activation_function.__name__ == 'relu':
                # ReLU gradient
                activation_derivative =  1.0 if self.value > 0 else 0.0 # gradient is 1 for positive values, 0 otherwise (relu is y=x for x > 0, y=0 otherwise)
            
            elif self.activation_function.__name__ == 'sigmoid':
                # Sigmoid gradient
                sigmoid_val = self._sigmoid(self.last_weighted_sum)
                activation_derivative = sigmoid_val * (1 - sigmoid_val)

            else:
                raise NotImplementedError(f"Gradient calculation for activation function '{self.activation_function.__name__}' is not implemented.")
            
        else:
            # Default sigmoid gradient
            sigmoid_val = self._sigmoid(self.last_weighted_sum)
            activation_derivative = sigmoid_val * (1 - sigmoid_val)  # derivative of sigmoid is sigmoid(x) * (1 - sigmoid(x))

        self.gradient = target * activation_derivative

        # Update edge gradients (for weights)
        for i, edge in enumerate(self.edges):
            # Fix: Check if we have a corresponding input to avoid IndexError
            if i < len(self.inputs):
                edge.gradient = self.gradient * self.inputs[i]
            else:
                edge.gradient = 0.0  # No input for this edge
        
        # Store bias gradient on the neuron itself
        self.bias_gradient = self.gradient

    def update_weights(self, learning_rate: float):
        """Update the weights and biases of the edges connected to this neuron.

        Args:
            learning_rate (float): The learning rate for weight updates.
        """
        # Update edge weights
        for edge in self.edges:
            edge.weight -= learning_rate * edge.gradient
        
        # Update the neuron's own bias
        self.bias -= learning_rate * self.bias_gradient
        
        
            
