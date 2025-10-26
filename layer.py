"""
LAYER MODULE
============

This module implements a Layer - a collection of neurons working together.

WHAT IS A LAYER?
----------------
A layer is like a team of neurons that:
1. All receive the SAME inputs
2. Each neuron processes inputs INDEPENDENTLY
3. Together they produce MULTIPLE outputs (one per neuron)

REAL-WORLD ANALOGY:
-------------------
Imagine a job interview panel with 3 people:
- Each person (neuron) sees the same candidate information (inputs)
- Each person has their own opinion/weights (different perspectives)
- Each person gives a score (output)
- Together they provide a comprehensive evaluation (layer output)

USE CASES:
----------
- Feature extraction: Each neuron learns to detect different patterns
- Dimensionality transformation: Convert N inputs to M outputs
- Parallel processing: Multiple decisions from same information
- Hidden representations: Transform data to more useful forms

EXAMPLE ARCHITECTURE:
---------------------
Input Layer (3 features) → Hidden Layer 1 (4 neurons) → Hidden Layer 2 (4 neurons) → Output (1 neuron)
      [x1, x2, x3]    →      [n1, n2, n3, n4]     →      [n5, n6, n7, n8]      →      [prediction]
"""

from neuron import Neuron


class Layer:
    """
    A layer of neurons that process inputs in parallel.
    
    Think of it as a row of neurons in a neural network diagram.
    
    ARCHITECTURE:
    -------------
    Input: [x1, x2, x3]
           ↓    ↓    ↓
         ┌────────────┐
         │  Neuron 1  │ → output 1
         ├────────────┤
         │  Neuron 2  │ → output 2
         ├────────────┤
         │  Neuron 3  │ → output 3
         └────────────┘
    
    Each neuron gets ALL inputs but has DIFFERENT weights.
    
    EXAMPLE:
    --------
    # Create a layer with 4 neurons, each accepting 3 inputs
    layer = Layer(nin=3, nout=4, activation='tanh')
    
    # Process some inputs
    inputs = [Value(1.0), Value(2.0), Value(-1.0)]
    outputs = layer(inputs)  # Returns list of 4 outputs
    """
    
    def __init__(self, nin, nout, activation='linear', label=""):
        """
        Initialize a layer of neurons.
        
        Args:
            nin (int): Number of inputs each neuron receives
                      Example: nin=3 means each neuron gets 3 values
            
            nout (int): Number of neurons in this layer
                       Example: nout=4 creates 4 parallel neurons
            
            activation (str): Activation function for ALL neurons in layer
                            - 'linear': No transformation (regression)
                            - 'tanh': Output between -1 and 1 (hidden layers)
                            - 'relu': Positive values only (deep networks)
            
            label (str): Optional prefix for neuron names (visualization)
        
        WHAT HAPPENS HERE:
        ------------------
        1. Create 'nout' neurons
        2. Each neuron takes 'nin' inputs
        3. All neurons use the same activation function
        4. Each neuron has DIFFERENT random weights (learns different features)
        
        MEMORY NOTE:
        ------------
        A layer with nin=10, nout=20 has:
        - 20 neurons
        - Each neuron has 10 weights + 1 bias = 11 parameters
        - Total: 20 × 11 = 220 learnable parameters
        """
        
        # Create a list of neurons
        # List comprehension: [create neuron] for i in range(nout)
        # Each neuron gets a unique label like "L1N0", "L1N1", etc.
        self.neurons = [
            Neuron(nin, activation=activation, label=f"{label}N{i}")
            for i in range(nout)
        ]
        
        # Store dimensions for reference
        self.nin = nin    # Number of inputs per neuron
        self.nout = nout  # Number of neurons in layer

    def __call__(self, x):
        """
        Process inputs through all neurons in the layer.
        This is called when you use: outputs = layer(inputs)
        
        Args:
            x (list): List of input Values
                     Example: [Value(1.0), Value(2.0), Value(3.0)]
        
        Returns:
            list or Value: 
                - If nout > 1: Returns list of outputs [out1, out2, ...]
                - If nout = 1: Returns single output (unwrapped from list)
        
        HOW IT WORKS:
        -------------
        1. Give the SAME inputs to EVERY neuron
        2. Each neuron computes its own output independently
        3. Collect all outputs into a list
        4. Return the list (or single value if only 1 neuron)
        
        EXAMPLE FLOW:
        -------------
        inputs = [1.0, 2.0]
        
        Neuron 0: weights=[0.5, -0.3], bias=0.1
                 output = tanh(0.5*1.0 + -0.3*2.0 + 0.1) = tanh(-0.5) = -0.46
        
        Neuron 1: weights=[-0.2, 0.8], bias=-0.5
                 output = tanh(-0.2*1.0 + 0.8*2.0 + -0.5) = tanh(0.9) = 0.72
        
        layer(inputs) = [-0.46, 0.72]
        """
        
        # Run each neuron on the inputs
        # 'n(x)' calls the neuron's __call__ method
        # This creates a list: [neuron0(x), neuron1(x), neuron2(x), ...]
        outs = [n(x) for n in self.neurons]
        
        # If there's only one neuron, return just its output (not a list)
        # This makes single-output layers more convenient to use
        # Otherwise, return the list of all outputs
        return outs[0] if len(outs) == 1 else outs
    
    def __repr__(self):
        """
        String representation of the layer.
        Shows all neurons in this layer when printed.
        
        Example output: "Layer of [Neuron(3, tanh), Neuron(3, tanh)]"
        """
        # Join all neuron representations with commas
        # str(n) calls each neuron's __repr__ method
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"

    def parameters(self):
        """
        Get all learnable parameters from all neurons in this layer.
        
        Returns:
            list: Flat list of all Value parameters
                  Format: [n0_w0, n0_w1, ..., n0_b, n1_w0, n1_w1, ..., n1_b, ...]
        
        WHY THIS MATTERS:
        -----------------
        During training, we need to update ALL parameters in the layer.
        This method collects them all in one convenient list.
        
        STRUCTURE:
        ----------
        If layer has 2 neurons, each with 3 inputs:
        [
            # Neuron 0 parameters
            w0, w1, w2, bias,
            # Neuron 1 parameters  
            w0, w1, w2, bias
        ]
        Total: 2 neurons × 4 parameters = 8 parameters
        
        EXAMPLE:
        --------
        layer = Layer(nin=3, nout=2)
        params = layer.parameters()
        print(f"Layer has {len(params)} learnable parameters")
        
        # Update all parameters (gradient descent)
        for param in params:
            param.data -= learning_rate * param.grad
        """
        
        # Nested list comprehension:
        # 1. For each neuron in self.neurons
        # 2. Get that neuron's parameters (which is a list)
        # 3. For each parameter in that list
        # 4. Add it to the flat result list
        #
        # This flattens: [[n0_params], [n1_params], ...] → [all_params]
        return [p for n in self.neurons for p in n.parameters()]
