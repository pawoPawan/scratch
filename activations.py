"""
ACTIVATION FUNCTIONS MODULE
============================

This module provides activation functions for neural networks.

WHAT ARE ACTIVATION FUNCTIONS?
-------------------------------
Activation functions add non-linearity to neural networks, allowing them
to learn complex patterns that go beyond simple linear relationships (Y = MX + C).

Think of activation functions as "decision makers" that transform the raw
weighted sum into a more useful output.

REAL-WORLD ANALOGY:
-------------------
Imagine deciding whether to wear a jacket:
- Linear (no activation): Temperature × importance = decision number
  Problem: You get weird values like "wear 2.7 jackets" or "wear -3 jackets"
  
- With activation (e.g., sigmoid): Temperature → probability between 0 and 1
  Result: "75% likely to wear jacket" (makes sense!)

Activation functions squash outputs into useful ranges and add the ability
to model curved, non-linear decision boundaries.

WHY DO WE NEED MULTIPLE ACTIVATIONS?
-------------------------------------
Different tasks need different behaviors:
- tanh: Outputs from -1 to +1, zero-centered
- ReLU: Fast, prevents vanishing gradients, most popular
- sigmoid: Outputs 0 to 1, good for probabilities
- Leaky ReLU: Fixes "dying ReLU" problem

WITHOUT ACTIVATION FUNCTIONS:
------------------------------
A deep neural network without activations is just:
Y = M_n(...M_2(M_1 X + C_1) + C_2...) + C_n
Which simplifies to: Y = M_total × X + C_total (still just a line!)

WITH ACTIVATION FUNCTIONS:
---------------------------
Each layer can learn curved, non-linear transformations:
Y = activation(M_n × activation(M_2 × activation(M_1 X + C_1) + C_2) + C_n)
Now we can model ANY function! (Universal approximation theorem)

USE CASES:
----------
- Hidden layers: ReLU (default choice), tanh (older networks)
- Output layer (classification): sigmoid (binary), softmax (multi-class)
- Output layer (regression): linear (no activation)
- Special cases: Leaky ReLU (when ReLU neurons die)

KEY MATHEMATICAL PROPERTIES:
-----------------------------
For backpropagation to work, activation functions must be:
1. Differentiable (almost everywhere)
2. Non-linear (otherwise network collapses to linear)
3. Monotonic (usually, for easier optimization)
"""

import math
from value import Value


class Activation:
    """
    Container for activation functions.
    
    Each activation function:
    1. Takes a Value object as input
    2. Returns a Value object with proper gradient tracking
    3. Implements its own _backward function
    """
    
    @staticmethod
    def tanh(x):
        """
        Hyperbolic tangent activation function.
        
        WHAT IS TANH?
        -------------
        tanh(x) squashes any input to range (-1, 1).
        
        Shape: S-curve (sigmoid-like)
        - Large negative input → -1
        - Zero input → 0
        - Large positive input → +1
        
        Formula: tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)
        
        WHY USE IT?
        -----------
        - Adds non-linearity (makes neural networks powerful)
        - Zero-centered (mean output is 0, helps learning)
        - Smooth gradient (good for optimization)
        - Popular in RNNs and older networks
        - Bounded output prevents explosion
        
        WHEN TO USE:
        ------------
        - Hidden layers in shallow networks
        - When you want zero-centered outputs
        - RNNs and LSTMs (historically popular)
        - When outputs should be symmetric around zero
        
        MATHEMATICAL PROPERTIES:
        ------------------------
        Forward:  tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)
        Backward: d(tanh)/dx = 1 - tanh²(x) = 1 - y²
        
        This is beautiful! The gradient depends only on the output:
        gradient = 1 - (output)²
        
        GRADIENT BEHAVIOR:
        ------------------
        - When |output| ≈ 0: gradient ≈ 1 (steep, learns fast)
        - When |output| ≈ 1: gradient ≈ 0 (flat, learns slowly)
        
        This is called "vanishing gradient" at extremes:
        - For very large or very small inputs, gradient → 0
        - Makes it harder to train very deep networks
        
        COMPARISON TO OTHER ACTIVATIONS:
        ---------------------------------
        vs ReLU:     Slower, but zero-centered
        vs sigmoid:  Steeper gradient, zero-centered
        vs linear:   Non-linear (that's the point!)
        
        Args:
            x (Value): Input value to apply tanh to
            
        Returns:
            Value: Output with tanh applied and gradient tracking enabled
            
        Example:
            >>> x = Value(0.5)
            >>> y = Activation.tanh(x)
            >>> print(y.data)  # ≈ 0.46
            >>> y.backward()
            >>> print(x.grad)  # ≈ 0.79 (gradient flows back)
        
        Raises:
            TypeError: If input is not a Value object
        """
        if not isinstance(x, Value):
            raise TypeError("Input must be a Value object")
        
        # FORWARD PASS: Calculate tanh(x)
        # Using math.tanh() for numerical stability
        t = math.tanh(x.data)
        
        # Create output Value with gradient tracking
        # _children=(x,) means this value depends on x
        # op='tanh' labels this operation for visualization
        out = Value(t, _children=(x,), op='tanh')
        
        # BACKWARD PASS: Define how to calculate gradients
        def _backward():
            # Derivative: d(tanh)/dx = 1 - tanh²(x)
            # Using output value t instead of recalculating tanh
            # Chain rule: x.grad += (local gradient) × (gradient from output)
            x.grad += (1 - t**2) * out.grad
        
        # Attach backward function to output
        out._backward = _backward
        
        return out
    
    @staticmethod
    def relu(x):
        """
        ReLU (Rectified Linear Unit) activation function.
        
        WHAT IS RELU?
        -------------
        ReLU(x) = max(0, x)
        - Keeps positive values unchanged
        - Zeros out negative values
        
        Simple rule:
            If x > 0: output = x
            If x ≤ 0: output = 0
        
        Formula: f(x) = max(0, x)
        
        WHY USE IT?
        -----------
        - Very simple and fast (just one comparison!)
        - Doesn't saturate for positive values (no vanishing gradient)
        - Sparse activation (many neurons output 0, efficient)
        - **Default choice for modern deep networks**
        - Works great in practice! (despite simplicity)
        - Prevents vanishing gradient problem
        
        WHEN TO USE:
        ------------
        - Hidden layers in deep networks (default choice!)
        - Convolutional neural networks (CNNs)
        - Any deep architecture
        - When training speed matters
        
        MATHEMATICAL PROPERTIES:
        ------------------------
        Forward:  ReLU(x) = max(0, x)
        Backward: d(ReLU)/dx = 1 if x > 0, else 0
        
        Gradient rule (piecewise):
            If x > 0: gradient = 1 (pass through)
            If x ≤ 0: gradient = 0 (block)
        
        ReLU acts like a gate:
        - Open for positive values (gradient flows)
        - Closed for negative values (gradient stops)
        
        ADVANTAGES:
        -----------
        1. Computationally efficient (no exp, just max)
        2. No vanishing gradient for positive values
        3. Sparse representations (biological plausibility)
        4. Empirically works very well
        
        PROBLEMS:
        ---------
        **"Dying ReLU"**: If a neuron always outputs negative values,
        gradient is always 0, so it never learns. The neuron is "dead".
        
        This happens when:
        - Large negative weights push activation negative
        - High learning rate causes big weight jumps
        - Poor initialization
        
        Solutions:
        - LeakyReLU (allows small negative gradient)
        - Proper weight initialization (He initialization)
        - Reasonable learning rate
        - Batch normalization
        
        COMPARISON TO OTHER ACTIVATIONS:
        ---------------------------------
        vs tanh:     Faster, but not zero-centered
        vs sigmoid:  Much faster, no vanishing for positive
        vs linear:   Non-linear for positive values
        
        Args:
            x (Value): Input value to apply ReLU to
            
        Returns:
            Value: Output with ReLU applied and gradient tracking enabled
            
        Example:
            >>> # Positive input
            >>> x = Value(2.0)
            >>> y = Activation.relu(x)
            >>> print(y.data)  # 2.0 (unchanged)
            >>> y.backward()
            >>> print(x.grad)  # 1.0 (gradient passes through)
            
            >>> # Negative input
            >>> x = Value(-2.0)
            >>> y = Activation.relu(x)
            >>> print(y.data)  # 0.0 (zeroed out)
            >>> y.backward()
            >>> print(x.grad)  # 0.0 (gradient blocked)
        
        Raises:
            TypeError: If input is not a Value object
        """
        if not isinstance(x, Value):
            raise TypeError("Input must be a Value object")
        
        # FORWARD PASS: Calculate max(0, x)
        # If x is positive, keep it; otherwise, output 0
        out = Value(max(0, x.data), _children=(x,), op='ReLU')
        
        # BACKWARD PASS: Define how to calculate gradients
        def _backward():
            # Gradient is 1 if input was positive, 0 otherwise
            # (out.data > 0) gives True/False, which becomes 1/0 in multiplication
            # This is the gate: pass through gradient if positive, block if negative
            x.grad += (out.data > 0) * out.grad
        
        # Attach backward function to output
        out._backward = _backward
        
        return out
    
    @staticmethod
    def sigmoid(x):
        """
        Sigmoid activation function.
        
        WHAT IS SIGMOID?
        ----------------
        Sigmoid(x) = 1 / (1 + e^(-x))
        - Squashes any input to range (0, 1)
        - S-shaped curve (similar to tanh but shifted)
        
        Output range: (0, 1)
        - Large negative input → 0
        - Zero input → 0.5
        - Large positive input → 1
        
        Formula: σ(x) = 1 / (1 + e^(-x))
        
        WHY USE IT?
        -----------
        - Output interpretable as probability (0 to 1 range)
        - Smooth and differentiable everywhere
        - Historically popular (before ReLU)
        - Perfect for binary classification output
        - Bounded output prevents explosion
        
        WHEN TO USE:
        ------------
        - **Output layer for binary classification** (most common!)
        - When you need probabilities (0 to 1)
        - Gating mechanisms in LSTMs
        - Attention mechanisms
        - Avoid for hidden layers (use ReLU instead)
        
        MATHEMATICAL PROPERTIES:
        ------------------------
        Forward:  σ(x) = 1 / (1 + e^(-x))
        Backward: dσ/dx = σ(x) * (1 - σ(x))
        
        Beautiful property: Derivative depends only on output!
        gradient = output × (1 - output)
        
        GRADIENT BEHAVIOR:
        ------------------
        - When output ≈ 0.5: gradient ≈ 0.25 (maximum)
        - When output ≈ 0 or 1: gradient ≈ 0 (vanishing!)
        
        **Vanishing gradient problem**: For extreme inputs, gradient
        becomes very small, making it hard to train deep networks.
        
        WHY NOT USE IN HIDDEN LAYERS?
        ------------------------------
        1. **Vanishing gradients**: Saturates at extremes
        2. **Not zero-centered**: Outputs always positive (0 to 1)
           This causes zig-zagging during optimization
        3. **Slow**: Exponential operation is expensive
        4. **ReLU is better**: Faster, no vanishing for positive values
        
        COMPARISON TO OTHER ACTIVATIONS:
        ---------------------------------
        vs tanh:     Similar shape, but output [0,1] not [-1,1]
        vs ReLU:     Slower, vanishing gradient, but bounded
        vs softmax:  Sigmoid for binary, softmax for multi-class
        
        Args:
            x (Value): Input value to apply sigmoid to
            
        Returns:
            Value: Output with sigmoid applied (between 0 and 1)
            
        Example:
            >>> x = Value(0.0)
            >>> y = Activation.sigmoid(x)
            >>> print(y.data)  # 0.5 (at zero, sigmoid outputs 0.5)
            >>> y.backward()
            >>> print(x.grad)  # 0.25 (maximum gradient at x=0)
            
            >>> x = Value(5.0)  # Large positive
            >>> y = Activation.sigmoid(x)
            >>> print(y.data)  # ≈ 0.993 (close to 1)
            >>> y.backward()
            >>> print(x.grad)  # ≈ 0.007 (small gradient, saturated!)
        
        Raises:
            TypeError: If input is not a Value object
        """
        if not isinstance(x, Value):
            raise TypeError("Input must be a Value object")
        
        # FORWARD PASS: Calculate sigmoid
        # Formula: σ(x) = 1 / (1 + e^(-x))
        # Squashes input to (0, 1) range - interpretable as probability
        sig = 1 / (1 + math.exp(-x.data))
        
        # Create output Value with gradient tracking
        out = Value(sig, _children=(x,), op='sigmoid')
        
        # BACKWARD PASS: Define how to calculate gradients
        # Derivative: dσ/dx = σ(x) * (1 - σ(x))
        def _backward():
            # Beautiful property: gradient depends only on output!
            # Chain rule: x.grad += (local gradient) × (gradient from output)
            x.grad += sig * (1 - sig) * out.grad
        
        # Attach backward function to output
        out._backward = _backward
        
        return out
    
    @staticmethod
    def leaky_relu(x, alpha=0.01):
        """
        Leaky ReLU activation function.
        
        WHAT IS LEAKY RELU?
        -------------------
        Leaky ReLU is a variant of ReLU that allows a small gradient for
        negative values instead of completely blocking them.
        
        Formula:
            If x > 0: output = x
            If x ≤ 0: output = α × x  (where α is small, like 0.01)
        
        This solves the "dying ReLU" problem by allowing small negative gradients!
        
        WHY USE IT?
        -----------
        - Fixes "dying ReLU" problem (neurons can recover from negative values)
        - Allows negative values to still contribute (slightly)
        - Still computationally efficient (just multiplication)
        - Often outperforms ReLU in practice
        - No saturation for any input
        
        WHEN TO USE:
        ------------
        - When you experience dying ReLU neurons
        - Deep networks where some neurons stop learning
        - When you want all neurons to contribute
        - Good default alternative to ReLU
        
        MATHEMATICAL PROPERTIES:
        ------------------------
        Forward:  f(x) = max(αx, x) = x if x > 0, else αx
        Backward: df/dx = 1 if x > 0, else α
        
        Gradient:
            If x > 0: gradient = 1 (full gradient, like ReLU)
            If x ≤ 0: gradient = α (small but non-zero!)
        
        COMPARISON TO RELU:
        -------------------
        ReLU:        Negative values → output 0, gradient 0 (can die)
        Leaky ReLU:  Negative values → small output, small gradient (recoverable)
        
        ADVANTAGES OVER RELU:
        ---------------------
        1. No dying neurons (always has gradient)
        2. Can recover from negative pre-activations
        3. Often better performance in practice
        4. Still very fast (no exponentials)
        
        DISADVANTAGES:
        --------------
        1. One extra hyperparameter (α)
        2. Slightly more complex than ReLU
        3. Not as biologically plausible
        
        TYPICAL ALPHA VALUES:
        ---------------------
        - α = 0.01: Most common (1% slope for negative)
        - α = 0.1:  More aggressive
        - α = 0.001: Very conservative
        
        VARIANTS:
        ---------
        - Parametric ReLU (PReLU): α is learned during training
        - Randomized Leaky ReLU: α is random
        - ELU: Exponential function for negative values
        
        COMPARISON TO OTHER ACTIVATIONS:
        ---------------------------------
        vs ReLU:     Fixes dying neuron problem
        vs tanh:     Faster, unbounded for positive
        vs ELU:      Simpler, but ELU is smoother
        
        Args:
            x (Value): Input value to apply Leaky ReLU to
            alpha (float): Slope for negative values (default 0.01)
            
        Returns:
            Value: Output with Leaky ReLU applied
            
        Example:
            >>> # Positive input (same as ReLU)
            >>> x = Value(2.0)
            >>> y = Activation.leaky_relu(x, alpha=0.01)
            >>> print(y.data)  # 2.0 (unchanged)
            >>> y.backward()
            >>> print(x.grad)  # 1.0 (full gradient)
            
            >>> # Negative input (different from ReLU!)
            >>> x = Value(-2.0)
            >>> y = Activation.leaky_relu(x, alpha=0.01)
            >>> print(y.data)  # -0.02 (small but non-zero!)
            >>> y.backward()
            >>> print(x.grad)  # 0.01 (small gradient, neuron can recover!)
        
        Raises:
            TypeError: If input is not a Value object
        """
        if not isinstance(x, Value):
            raise TypeError("Input must be a Value object")
        
        # FORWARD PASS: Calculate Leaky ReLU
        # If positive, keep it; if negative, multiply by alpha (small slope)
        out_data = x.data if x.data > 0 else alpha * x.data
        
        # Create output Value with gradient tracking
        out = Value(out_data, _children=(x,), op='LeakyReLU')
        
        # BACKWARD PASS: Define how to calculate gradients
        def _backward():
            # Gradient is 1 for positive, α for negative
            # Key difference from ReLU: Negative values get α instead of 0!
            # This allows "dead" neurons to recover
            grad = 1.0 if x.data > 0 else alpha
            x.grad += grad * out.grad
        
        # Attach backward function to output
        out._backward = _backward
        
        return out