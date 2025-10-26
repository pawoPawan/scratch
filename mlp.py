"""
MLP (MULTI-LAYER PERCEPTRON) MODULE
====================================

This module implements a complete neural network by stacking multiple layers.

WHAT IS AN MLP?
---------------
An MLP is a complete neural network made of:
1. Input layer (your data)
2. Hidden layers (where the "magic" happens - feature extraction)
3. Output layer (final prediction/decision)

REAL-WORLD ANALOGY:
-------------------
Think of it like a decision-making hierarchy in a company:

Level 1 (Input): Raw data collectors gather information
         ↓
Level 2 (Hidden Layer 1): Junior analysts process data
         ↓
Level 3 (Hidden Layer 2): Senior analysts refine insights
         ↓
Level 4 (Output): Executive makes final decision

Each level transforms the information to be more useful for the next level.

WHY "DEEP" LEARNING?
--------------------
- First layer: Detects simple patterns (edges in images, common words in text)
- Middle layers: Combines simple patterns into complex ones (shapes, phrases)
- Last layers: High-level concepts (objects, sentiment)

Example (Image Recognition):
Layer 1: Detects edges and colors
Layer 2: Combines edges into shapes
Layer 3: Combines shapes into parts (wheels, windows)
Layer 4: Recognizes objects (car, house)

USE CASES:
----------
- Image Classification: "Is this a cat or dog?"
- Text Analysis: "Is this review positive or negative?"
- Game Playing: "What move should I make?"
- Recommendations: "What movie will user like?"
- Prediction: "Will customer churn?"
"""

from layer import Layer


class MLP:
    """
    Multi-Layer Perceptron: A complete feedforward neural network.
    
    ARCHITECTURE:
    -------------
    Input → Hidden Layer 1 → Hidden Layer 2 → ... → Output Layer
    
    Example: MLP(3, [4, 4, 1])
    
      Input (3)     Hidden 1 (4)   Hidden 2 (4)   Output (1)
        x1 ────┐
        x2 ────┼──→ [n n n n] ──→ [n n n n] ──→   [n]   ──→ prediction
        x3 ────┘
    
    DATA FLOW:
    ----------
    1. Raw features enter the network
    2. Each layer transforms the data
    3. Hidden layers learn useful representations
    4. Output layer makes the final prediction
    
    EXAMPLE:
    --------
    # Create a network: 3 inputs → 5 hidden → 5 hidden → 1 output
    model = MLP(nin=3, nouts=[5, 5, 1], activation='tanh')
    
    # Make a prediction
    inputs = [Value(1.0), Value(2.0), Value(-1.0)]
    prediction = model(inputs)
    
    # Train it
    prediction.backward()
    for p in model.parameters():
        p.data -= 0.01 * p.grad  # Gradient descent step
    """
    
    def __init__(self, nin, nouts, activation='tanh'):
        """
        Initialize a Multi-Layer Perceptron.
        
        Args:
            nin (int): Number of input features
                      Example: nin=3 for [temperature, humidity, pressure]
            
            nouts (list): Number of neurons in each layer (including output)
                         Example: [4, 4, 1] means:
                         - Hidden layer 1: 4 neurons
                         - Hidden layer 2: 4 neurons
                         - Output layer: 1 neuron
            
            activation (str): Activation for hidden layers
                            - 'tanh': Good default (outputs between -1 and 1)
                            - 'relu': Popular for deep networks
                            - 'linear': Rarely used for hidden layers
                            
                            Note: Output layer always uses 'linear' (no activation)
        
        DESIGN DECISIONS:
        -----------------
        Q: Why is output layer linear?
        A: Output layer should produce raw scores for:
           - Regression: Predict any real number
           - Classification: Scores before softmax/sigmoid
        
        Q: Why use activation on hidden layers?
        A: Without activation, multiple layers collapse to one linear layer.
           Activation adds non-linearity = more powerful = can learn complex patterns.
        
        NETWORK SIZE CALCULATION:
        -------------------------
        Example: MLP(3, [4, 4, 1])
        
        Layer 1: 3 inputs → 4 outputs
                 Parameters: 4 × (3 weights + 1 bias) = 16
        
        Layer 2: 4 inputs → 4 outputs
                 Parameters: 4 × (4 weights + 1 bias) = 20
        
        Layer 3: 4 inputs → 1 output
                 Parameters: 1 × (4 weights + 1 bias) = 5
        
        Total: 16 + 20 + 5 = 41 learnable parameters
        """
        
        # Combine input size with output sizes to get all layer sizes
        # Example: nin=3, nouts=[4, 2]
        #          sizes = [3, 4, 2]
        #          This means: 3→4 (first layer), 4→2 (second layer)
        sizes = [nin] + nouts
        
        # Create list to store all layers
        self.layers = []
        
        # Build each layer
        # range(len(nouts)) gives us: 0, 1, 2, ... (one per layer)
        for i in range(len(nouts)):
            # Determine if this is the output layer
            # Output layer is the last one: i == len(nouts) - 1
            is_output_layer = (i == len(nouts) - 1)
            
            # Choose activation function
            # Hidden layers: use specified activation (tanh, relu, etc.)
            # Output layer: use 'linear' (no activation)
            act = 'linear' if is_output_layer else activation
            
            # Create the layer
            # sizes[i] = number of inputs to this layer
            # sizes[i+1] = number of neurons in this layer (number of outputs)
            # label helps with debugging/visualization
            layer = Layer(
                nin=sizes[i],
                nout=sizes[i+1],
                activation=act,
                label=f"L{i}_"
            )
            
            # Add layer to our network
            self.layers.append(layer)
    
    def __call__(self, x):
        """
        Forward pass: Process input through all layers to get prediction.
        This is called when you use: output = model(input)
        
        Args:
            x (list): Input features as list of Values
                     Example: [Value(1.0), Value(2.0), Value(3.0)]
        
        Returns:
            Value or list: Network output
                          - Single output: Returns Value
                          - Multiple outputs: Returns list of Values
        
        HOW IT WORKS:
        -------------
        1. Start with raw input
        2. Pass through layer 1 → get intermediate representation
        3. Pass through layer 2 → get another representation
        4. ... continue through all layers ...
        5. Final layer output is the prediction
        
        DETAILED EXAMPLE:
        -----------------
        MLP(2, [3, 1]) with input [1.0, 2.0]
        
        Step 1: Input
                x = [1.0, 2.0]
        
        Step 2: Layer 1 (2→3 with tanh)
                x = layer1(x) = [0.5, -0.3, 0.8]  # 3 values
        
        Step 3: Layer 2 (3→1 with linear)
                x = layer2(x) = [0.42]  # 1 value
        
        Step 4: Return
                return 0.42  # Single value (unwrapped from list)
        
        KEY INSIGHT:
        ------------
        Each layer transforms the data into a new "representation"
        that (hopefully) is more useful for making predictions.
        """
        
        # Start with the input
        # x is our "current data" that flows through the network
        # We'll update x at each layer
        
        # Pass through each layer sequentially
        for layer in self.layers:
            # Transform x using this layer
            # After this, x contains the output of this layer
            # which becomes the input to the next layer
            x = layer(x)
        
        # x now contains the final output
        # Return it (could be a single Value or list of Values)
        return x
    
    def parameters(self):
        """
        Get all learnable parameters from the entire network.
        
        Returns:
            list: All Value parameters from all layers
                  Format: [L1_params..., L2_params..., L3_params...]
        
        WHY THIS MATTERS:
        -----------------
        For training, we need to:
        1. Calculate gradients for ALL parameters
        2. Update ALL parameters using gradient descent
        
        This method gives us easy access to everything that needs updating.
        
        EXAMPLE USAGE:
        --------------
        # Training loop
        for epoch in range(100):
            # Forward pass
            prediction = model(inputs)
            loss = (prediction - target) ** 2
            
            # Backward pass
            loss.backward()
            
            # Update all parameters
            for p in model.parameters():
                p.data -= 0.01 * p.grad
            
            # Zero gradients for next iteration
            for p in model.parameters():
                p.grad = 0
        
        PARAMETER COUNT:
        ----------------
        Larger networks have more parameters:
        - More parameters = More learning capacity
        - More parameters = More training data needed
        - More parameters = Slower training
        - More parameters = Risk of overfitting
        
        Finding the right size is an art!
        """
        
        # Collect parameters from all layers
        # This flattens: [[L1_params], [L2_params], ...] → [all_params]
        #
        # Nested list comprehension:
        # - for layer in self.layers: iterate through each layer
        # - for p in layer.parameters(): get that layer's parameters
        # - Add each parameter p to the final flat list
        return [p for layer in self.layers for p in layer.parameters()]
    
    def __repr__(self):
        """
        String representation of the MLP.
        Shows the architecture when printed.
        
        Example output: "MLP of [Layer of [...], Layer of [...]]"
        """
        # Join all layer representations
        # The '\n  ' adds newlines and indentation for readability
        return f"MLP of [\n  {',\n  '.join(str(layer) for layer in self.layers)}\n]"
