import math

class Loss:
    """Base class for loss functions in a neural network."""
    def calculate_loss(self, predicted: list[float], actual: list[float]) -> float:
        """Calculate the loss between predicted and actual values.
        
        Args:            
            predicted (list[float]): The predicted values from the model.
            actual (list[float]): The actual target values.

        Returns:
            float: The calculated loss value.
        """
        raise NotImplementedError("This method should be overridden by subclasses.")

    def calculate_gradient(self, predicted: list[float], actual: list[float]) -> list[float]:
        """Calculate the gradient of the loss with respect to the predicted value.
        
        Args:
            predicted (list[float]): The predicted values from the model.
            actual (list[float]): The actual target values.

        Returns:
            list[float]: The gradient of the loss with respect to the predicted values.
        """
        raise NotImplementedError("This method should be overridden by subclasses.")
    
class MeanSquaredError(Loss):
    def calculate_loss(self, predicted: list[float], actual: list[float]) -> float:
        """Calculate the Mean Squared Error loss.
        
        Args:
            predicted (list[float]): The predicted values from the model.
            actual (list[float]): The actual target values.

        Returns:
            float: The Mean Squared Error loss value.
        """
        if len(predicted) != len(actual):
            raise ValueError("Predicted and actual lists must have the same length.")

        #* Calculate the Mean Squared Error
        # This is done by taking the average of the squared differences between predicted and actual values
        # The formula is: MSE = (1/n) * sum of (p - a)² where p is predicted, a is actual, and n is the number of elements
        return sum((p - a) ** 2 for p, a in zip(predicted, actual)) / len(actual)

    def calculate_gradient(self, predicted: list[float], actual: list[float]) -> list[float]:
        """Calculate the gradient of the Mean Squared Error loss.
        
        Args:
            predicted (list[float]): The predicted values from the model.
            actual (list[float]): The actual target values.

        Returns:
            list[float]: The gradient of the loss with respect to the predicted values.
        """
        if len(predicted) != len(actual):
            raise ValueError("Predicted and actual lists must have the same length.")

        #* Calculate the gradient of the Mean Squared Error
        # The gradient is the derivative of the MSE with respect to the predicted values
        # The formula is: gradient = (2/n) * (p - a) where p is predicted, a is actual, and n is the number of elements
        return [(p - a) * 2 / len(actual) for p, a in zip(predicted, actual)]