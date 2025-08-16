from typing import Optional

from .layer import Layer


class Model:
    def __init__(self, name: Optional[str] = None, layers: Optional[list[Layer]] = None):
        self.layers:list[Layer] = layers or []
        self.name = name or "Neural Network"
        self.is_compiled = False

    def add_layer(self, layer: Layer):
        self.layers.append(layer)

    def compile(self):
        """Compile the model."""
        if not self.layers:
            raise ValueError("Model must have at least one layer before compiling.")
        print(f"Compiling model '{self.name}' with {len(self.layers)} layers.")
        print(f"Architecture: {[layer.name for layer in self.layers]}")
        self.is_compiled = True

    def predict(self, inputs: list[float]) -> list[float]:
        """Make a prediction using the model.

        Args:
            inputs (list[float]): The input data for the model.

        Returns:
            list[float]: The output of the model.
        """
        if not self.is_compiled:
            raise RuntimeError("Model must be compiled before making predictions.")
        
        for layer in self.layers:
            inputs = layer.forward_pass(inputs)
        
        return inputs

    def train_step(self, inputs:list[float], targets:list[float], learning_rate:float = 0.01) -> float:
        """Perform a single training step on the model.

        Args:
            inputs (list[float]): The input data for the model.
            targets (list[float]): The target output values for the model.
            learning_rate (float, optional): The learning rate for weight updates. Defaults to 0.01.

        Returns:
            float: The loss value after the training step.
        """
        if not self.is_compiled:
            raise RuntimeError("Model must be compiled before training.")
        
        #* first we need to perform a forward pass through the model
        # we use the prdict method to get the outputs
        # this is a forward pass because we are passing the inputs through the model
        outputs = self.predict(inputs)

        #* then we calculate the loss using the Mean Squared Error loss function
        # just defaulting to this for now, but could be parameterized later
        from .training import loss
        loss_function = loss.MeanSquaredError()
        loss = loss_function.calculate_loss(outputs, targets)

        #* then we need to perform a backward pass through the model
        # this will calculate the gradients for each layer
        loss_gradients = loss_function.calculate_gradient(outputs, targets)
        current_gradients = loss_gradients

        #* we iterate through the layers in reverse order
        # this is because we need to calculate the gradients from the output layer to the input layer
        for layer in reversed(self.layers[1:]): # skip the input layer
            #* perform a backward pass through the layer
            # this will calculate the gradients for each neuron in the layer
            current_gradients = layer.backward_pass(current_gradients)
            #* then we update the current gradients to be used in the previous layer
            for neuron in layer.neurons:
                neuron.update_weights(learning_rate)

        return loss

    def train(self, training_data: list[tuple[list[float], list[float]]], epochs: int = 1, learning_rate: float = 0.01):
        """Train the model on the provided training data.

        Args:
            training_data (list[tuple[list[float], list[float]]]): A list of tuples where each tuple contains inputs and corresponding target outputs.
            epochs (int, optional): The number of epochs to train the model. Defaults to 1.
            learning_rate (float, optional): The learning rate for weight updates. Defaults to 0.01.
        """
        if not self.is_compiled:
            raise RuntimeError("Model must be compiled before training.")
        
        avg_loss = 0.0
        #* iterate over the number of epochs
        # for each epoch, we will go through the training data and perform a training step
        # this will update the weights of the model based on the inputs and targets
        for epoch in range(epochs):
            total_loss = 0.0
            for inputs, targets in training_data:
                #* perform a training step and get the loss
                # this will update the weights of the model based on the inputs and targets
                loss = self.train_step(inputs, targets, learning_rate)
                total_loss += loss

            avg_loss = total_loss / len(training_data)
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

        print(f"Training complete. Final loss: {avg_loss:.4f}")

    def summary(self):
        """Prints a summary of the model's architecture."""
        print(f"\n=== Model: {self.name} ===")
        total_params = 0
        
        for i, layer in enumerate(self.layers):
            layer_name = layer.name or f"Layer_{i}"
            print(f"{layer_name}: {layer.num_neurons} neurons")
            
            # Calculate parameters (weights + biases) for this layer
            if i > 0:  # Skip input layer for parameter counting
                prev_layer_size = self.layers[i-1].num_neurons
                layer_params = layer.num_neurons * (prev_layer_size + 1)  # +1 for bias
                total_params += layer_params
                print(f"  Parameters: {layer_params}")
        
        print(f"\nTotal parameters: {total_params}")
        print("=" * (len(self.name) + 16))