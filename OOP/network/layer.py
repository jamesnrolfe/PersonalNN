from typing import Callable, Optional

from .edge import Edge
from .neuron import Neuron

class Layer:
    def __init__(
        self, 
        num_neurons:int, 
        activation_function:Optional[Callable] = None,
        name:Optional[str] = None
    ):
        """Initialize a layer in the neural network.

        Args:
            num_neurons (int): The number of neurons in the layer.
            activation_function (Optional[Callable], optional): The activation function to use for the neurons. Defaults to None.
            name (Optional[str], optional): The name of the layer. Defaults to None.
        """
        self.num_neurons = num_neurons
        self.neurons = [Neuron(activation_function=activation_function) for _ in range(num_neurons)]
        self.name = name

    def connect_to_previous_layer(self, previous_layer: "Layer"):
        """Connect this layer to the previous layer by creating edges between neurons."""
        
        for neuron in self.neurons: 
            #* for every neuron in this layer, we create edges FROM every neuron in the previous layer
            for prev_neuron in previous_layer.neurons:
                edge = Edge() # create a new edge connecting from previous neuron to current neuron
                neuron.add_edge(edge) # only the CURRENT neuron owns this edge

    def forward_pass(self, inputs: list[float]) -> list[float]:
        """Perform a forward pass through the layer. This calculates the outputs of all neurons in the layer based on the inputs.

        Args:
            inputs (list[float]): The inputs to the layer.

        Returns:
            list[float]: The outputs of the layer.
        """
        
        outputs = []
        
        # Check if this is an input layer (neurons have no edges)
        if self.neurons and len(self.neurons[0].edges) == 0:
            # Input layer: each neuron just passes through its corresponding input
            for i, neuron in enumerate(self.neurons):
                if i < len(inputs):
                    neuron.value = inputs[i]  # Store the input value directly
                    outputs.append(inputs[i])  # Pass through unchanged
                else:
                    neuron.value = 0.0
                    outputs.append(0.0)
        else:
            # Hidden/Output layer: each neuron processes all inputs from previous layer
            for neuron in self.neurons:
                outputs.append(neuron.calculate_output(inputs))
        
        return outputs
    
    def backward_pass(self, target: list[float]):
        """Perform a backward pass through the layer. This calculates the gradients for each neuron based on the target values.

        Args:
            target (list[float]): The target output values for the layer.
        """
       
        if len(target) != self.num_neurons:
            raise ValueError("Target list must have the same length as the number of neurons in the layer.")
        
        #* calculate the gradient for each neuron
        # this is done by calling the calculate_gradient method of each neuron
        for neuron, gradient in zip(self.neurons, target):
            neuron.calculate_gradient(gradient)

        #* calculate gradients to pass to the previous layer
        # this is done by summing the gradients of the edges
        prev_layer_gradients = []
        if self.neurons and self.neurons[0].edges:
            # Get the number of previous neurons from the first neuron's edges
            # This assumes all neurons in the layer have the same number of edges
            # which is true if the layer is connected to a previous layer (i.e. FC layer)
            num_prev_neurons = len(self.neurons[0].edges)

            #* go through each previous neuron and calculate the gradient
            for i in range(num_prev_neurons):
                gradient_sum: float = 0.0

                for neuron in self.neurons:
                    # sum the gradients of the edges for each previous neuron
                    gradient_sum += neuron.edges[i].gradient
                prev_layer_gradients.append(gradient_sum)  # add it to the list of gradients for the previous layer
        #* return the gradients to be used in the previous layer
        # this allows the previous layer to update its weights based on the gradients
        return prev_layer_gradients 
    
    def update_weights(self, learning_rate: float):
        """Update the weights of the edges in the layer based on the gradients calculated during the backward pass.

        Args:
            learning_rate (float): The learning rate to use for updating the weights.
        """
        
        #* for each neuron in the layer, we update the weights of the edges
        # this is done by calling the update_weights method of each neuron
        # which will update the weights of the edges based on the gradients
        # and the learning rate
        for neuron in self.neurons:
            neuron.update_weights(learning_rate)

    def get_outputs(self) -> list[float]:
        """Get the outputs of all neurons in the layer.
        
        Returns:
            list[float]: The outputs of the layer.
        """
        
        return [neuron.value for neuron in self.neurons]
