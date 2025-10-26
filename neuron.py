"""
NEURON MODULE
=============

This module implements a single artificial neuron (also called a perceptron).

WHAT IS A NEURON?
-----------------
Think of a neuron like a decision-maker that:
1. Takes multiple inputs (like sensors)
2. Weighs each input by importance (weights)
3. Adds them up with a bias (like a baseline adjustment)
4. Passes the result through an activation function (like a filter)

REAL-WORLD ANALOGY:
Imagine you're deciding whether to go outside based on:
- Temperature (weight: 0.5, important)
- Rain probability (weight: -0.8, very important, negative means we dislike rain)
- Your energy level (weight: 0.3, somewhat important)
- Baseline mood (bias: 0.2)

The neuron calculates a score and decides based on that.

USE CASES:
- Image recognition (each pixel is an input)
- Text classification (word features as inputs)
- Game AI (game state as inputs)
- Recommendation systems (user preferences as inputs)
"""

import random
from value import Value


class Neuron:
    """
    A single artificial neuron that mimics how brain neurons work.
    
    COMPONENTS:
    -----------
    - Weights (w): How important each input is (learned during training)
    - Bias (b): A baseline adjustment (also learned)
    - Activation: A function that adds non-linearity (makes it powerful)
    
    EXAMPLE:
    --------
    # Create a neuron that takes 3 inputs
    neuron = Neuron(nin=3, activation='tanh')
    
    # Give it some inputs
    inputs = [Value(1.0), Value(-0.5), Value(2.0)]
    
    # Get the output
    output = neuron(inputs)
    """
    
    def __init__(self, nin, activation='linear', label=""):
        """
        Initialize a neuron.
        
        Args:
            nin (int): Number of inputs this neuron accepts
                       Example: nin=3 means neuron expects 3 input values
            
            activation (str): Type of activation function
                            - 'linear': No transformation (output = input)
                            - 'tanh': Squashes output between -1 and 1 (good for hidden layers)
                            - 'relu': Keeps positive values, zeros out negative (popular choice)
            
            label (str): Optional name for this neuron (helps with visualization)
        
        WHAT HAPPENS HERE:
        ------------------
        1. Create random weights for each input (between -1 and 1)
        2. Create a random bias (also between -1 and 1)
        3. Store the activation function type
        """
        
        # Create one weight for each input
        # Example: if nin=3, we create [w0, w1, w2]
        # Each weight is a Value object (supports automatic differentiation)
        # random.uniform(-1, 1) gives random number between -1 and 1
        self.w = [Value(random.uniform(-1, 1), label=f"{label}w{i}") for i in range(nin)]
        
        # Create the bias (a single Value)
        # Bias is like a "threshold" - it shifts the neuron's output
        self.b = Value(random.uniform(-1, 1), label=f"{label}b")
        
        # Store how many inputs this neuron expects
        self.nin = nin
        
        # Store which activation function to use
        self.activation = activation

    def __call__(self, x):
        """
        Compute the neuron's output for given inputs.
        This is called when you use: output = neuron(inputs)
        
        Args:
            x (list): List of input Values
                     Example: [Value(1.0), Value(2.0), Value(-0.5)]
        
        Returns:
            Value: The neuron's output after processing inputs
        
        MATHEMATICAL FORMULA:
        ---------------------
        output = activation(w0*x0 + w1*x1 + w2*x2 + ... + b)
        
        STEP-BY-STEP:
        -------------
        1. Multiply each input by its weight
        2. Add all those products together
        3. Add the bias
        4. Apply activation function
        """
        
        # Start with the bias
        # This is our "starting point" before we add the weighted inputs
        act = self.b
        
        # For each weight and input pair
        # zip(self.w, x) pairs up: (w0, x0), (w1, x1), (w2, x2), ...
        for wi, xi in zip(self.w, x):
            # Multiply weight by input and add to our running total
            # This is the "weighted" part of "weighted sum"
            act = act + wi * xi
        
        # Now apply the activation function
        # This adds non-linearity, making neural networks powerful
        
        if self.activation == 'tanh':
            # Tanh squashes output between -1 and 1
            # Good for: Hidden layers in neural networks
            # Shape: S-curve that flattens at extremes
            act = act.tanh()
            
        elif self.activation == 'relu':
            # ReLU keeps positive values, zeros out negative
            # Good for: Deep networks (prevents vanishing gradients)
            # Formula: max(0, x)
            act = act.relu()
            
        # If 'linear', do nothing (keep the raw weighted sum)
        # Good for: Output layers in regression tasks
        
        return act
    
    def __repr__(self):
        """
        String representation of the neuron.
        Makes it easy to see what this neuron looks like when printed.
        """
        return f"Neuron({self.nin}, {self.activation})"

    def parameters(self):
        """
        Get all learnable parameters (weights and bias).
        
        Returns:
            list: All Value objects that can be trained
                  Format: [w0, w1, w2, ..., b]
        
        WHY THIS MATTERS:
        -----------------
        During training, we need to update these parameters using gradients.
        This method gives us easy access to everything that needs updating.
        
        EXAMPLE:
        --------
        for param in neuron.parameters():
            param.data -= learning_rate * param.grad  # Gradient descent
        """
        # Combine weights and bias into one list
        # The + operator concatenates lists
        return self.w + [self.b]
