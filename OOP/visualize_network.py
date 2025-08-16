#!/usr/bin/env python3
"""
Neural Network Visualization Tool
Draws the network architecture with weights and biases
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from network.model import Model
from network.layer import Layer
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def sigmoid(x):
    """Sigmoid activation function."""
    import math
    return 1 / (1 + math.exp(-x))

def visualize_network(model, title="Neural Network", save_path=None):
    """
    Visualize the neural network with weights and biases
    
    Args:
        model: The trained neural network model
        title: Title for the visualization
        save_path: Optional path to save the figure
    """
    
    # Set up the figure
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Define positions for each layer
    layer_positions = []
    num_layers = len(model.layers)
    
    for i, layer in enumerate(model.layers):
        x = 1 + i * 2.5  # Spread layers horizontally
        layer_positions.append(x)
    
    # Colors for different weight strengths
    def get_weight_color(weight):
        """Return color based on weight strength"""
        abs_weight = abs(weight)
        if abs_weight < 0.5:
            return 'lightgray'
        elif abs_weight < 1.0:
            return 'orange' if weight > 0 else 'lightcoral'
        else:
            return 'darkgreen' if weight > 0 else 'darkred'
    
    def get_weight_thickness(weight):
        """Return line thickness based on weight strength"""
        return max(1, min(5, abs(weight) * 2))
    
    # Draw neurons and collect positions
    neuron_positions = []
    
    for layer_idx, layer in enumerate(model.layers):
        x = layer_positions[layer_idx]
        positions = []
        
        # Center neurons vertically
        if layer.num_neurons == 1:
            y_positions = [4]
        else:
            y_spacing = 6 / max(1, layer.num_neurons - 1) if layer.num_neurons > 1 else 0
            y_start = 4 - (layer.num_neurons - 1) * y_spacing / 2
            y_positions = [y_start + i * y_spacing for i in range(layer.num_neurons)]
        
        for neuron_idx, neuron in enumerate(layer.neurons):
            y = y_positions[neuron_idx]
            positions.append((x, y))
            
            # Draw neuron circle
            circle = patches.Circle((x, y), 0.2, facecolor='lightblue', 
                                  edgecolor='black', linewidth=1.5)
            ax.add_patch(circle)
            
            # Add neuron label
            ax.text(x, y, f'N{neuron_idx}', ha='center', va='center', 
                   fontsize=8, fontweight='bold')
            
            # Add bias value below neuron (skip input layer)
            if layer_idx > 0:  # Skip input layer
                bias_text = f'b={neuron.bias:.2f}'
                ax.text(x, y-0.4, bias_text, ha='center', va='center', 
                       fontsize=7, color='purple')
        
        neuron_positions.append(positions)
        
        # Add layer label
        ax.text(x, 7.5, layer.name or f'Layer {layer_idx}', 
               ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Draw connections (edges) with weights
    for layer_idx in range(1, len(model.layers)):  # Start from second layer
        current_layer = model.layers[layer_idx]
        current_positions = neuron_positions[layer_idx]
        prev_positions = neuron_positions[layer_idx - 1]
        
        for neuron_idx, neuron in enumerate(current_layer.neurons):
            neuron_pos = current_positions[neuron_idx]
            
            for edge_idx, edge in enumerate(neuron.edges):
                # Get the position of the previous neuron this edge connects from
                prev_pos = prev_positions[edge_idx]
                
                # Draw the connection line
                color = get_weight_color(edge.weight)
                thickness = get_weight_thickness(edge.weight)
                
                ax.plot([prev_pos[0], neuron_pos[0]], 
                       [prev_pos[1], neuron_pos[1]], 
                       color=color, linewidth=thickness, alpha=0.7)
                
                # Add weight label on the connection
                mid_x = (prev_pos[0] + neuron_pos[0]) / 2
                mid_y = (prev_pos[1] + neuron_pos[1]) / 2
                
                # Offset text slightly to avoid overlap
                offset_y = 0.1 if neuron_idx % 2 == 0 else -0.1
                
                ax.text(mid_x, mid_y + offset_y, f'{edge.weight:.2f}', 
                       ha='center', va='center', fontsize=6, 
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    
    # Add title
    ax.text(5, 0.5, title, ha='center', va='center', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Network visualization saved to: {save_path}")
    
    plt.show()

def test_and_gate_with_visualization():
    """Test AND gate and visualize the trained network"""
    
    print("=== Training AND Gate Network ===")
    
    # Training data for AND gate
    training_data = [
        ([0.0, 0.0], [0.0]),
        ([0.0, 1.0], [0.0]),
        ([1.0, 0.0], [0.0]),
        ([1.0, 1.0], [1.0])
    ]
    
    # Create a simpler model for clearer visualization
    model = Model(name="AND Gate Network")
    
    input_layer = Layer(2, name="Input Layer")
    # hidden_layer_1 = Layer(4, activation_function=sigmoid, name="Hidden Layer")
    # hidden_layer_2 = Layer(4, activation_function=sigmoid, name="Hidden Layer 2")
    output_layer = Layer(1, activation_function=sigmoid, name="Output Layer")
    
    model.add_layer(input_layer)
    # model.add_layer(hidden_layer_1)
    # model.add_layer(hidden_layer_2)
    model.add_layer(output_layer)
    
    # Connect layers
    # hidden_layer_1.connect_to_previous_layer(input_layer)
    # hidden_layer_2.connect_to_previous_layer(hidden_layer_1)
    output_layer.connect_to_previous_layer(input_layer)

    # Compile and train
    model.compile()
    
    print("Training...")
    model.train(training_data, epochs=500, learning_rate=1.0)
    
    print("\n=== Testing Trained Network ===")
    for inputs, targets in training_data:
        prediction = model.predict(inputs)
        error = abs(prediction[0] - targets[0])
        print(f"Input: {inputs} -> Predicted: {prediction[0]:.4f}, Target: {targets[0]}, Error: {error:.4f}")
    
    print("\n=== Visualizing Network ===")
    visualize_network(model, "Trained AND Gate Neural Network", "and_gate_network.png")
    
    return model

if __name__ == "__main__":
    # Check if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        test_and_gate_with_visualization()
    except ImportError:
        print("Matplotlib not found. Please install it with: pip install matplotlib")
        print("Visualization requires matplotlib for drawing the network.")
