"""
VALUE MODULE - Automatic Differentiation Engine
================================================

This module implements the core "Value" class that enables automatic differentiation.

WHAT IS AUTOMATIC DIFFERENTIATION?
-----------------------------------
Imagine you're driving and want to know how fast you're accelerating.
- Position: where you are (the VALUE)
- Velocity: how fast position changes (the DERIVATIVE/GRADIENT)
- The car automatically tracks both!

Similarly, Value tracks both:
1. The actual number (data)
2. How that number changes (gradient)

This is the SECRET SAUCE of deep learning!

REAL-WORLD ANALOGY:
-------------------
Think of a Value like a GPS tracker on a hiking trail:
- data: Your current elevation (500m)
- grad: How much you need to adjust to reach the peak

As you hike (forward pass), the GPS records your path.
When you look back (backward pass), it tells you how steep each section was.

WHY DO WE NEED THIS?
---------------------
Neural networks learn by:
1. Making a prediction (forward pass)
2. Measuring the error
3. Figuring out HOW to adjust weights to reduce error (backward pass)

The "HOW" comes from gradients (derivatives).
Calculating gradients by hand is tedious and error-prone.
Automatic differentiation does it automatically!

USE CASES:
----------
- Training neural networks (adjust weights)
- Optimization problems (find minimum/maximum)
- Physics simulations (track forces and changes)
- Any problem where you need derivatives!

MATHEMATICAL FOUNDATION:
------------------------
Chain rule: If y = f(g(x)), then dy/dx = (dy/dg) × (dg/dx)

Example:
    y = (x + 2)²
    Let u = x + 2
    Then y = u²
    
    dy/dx = (dy/du) × (du/dx)
          = 2u × 1
          = 2(x + 2)

Value automates this for arbitrarily complex expressions!
"""


class Value:
    """
    A Value is a number that remembers how it was created.
    
    This enables automatic gradient calculation (backpropagation).
    
    COMPONENTS:
    -----------
    - data: The actual number (e.g., 5.0)
    - grad: The gradient (how output changes with this value)
    - _prev: Parent values that created this one (computation graph)
    - _backward: Function to propagate gradients backward
    - op: Operation that created this value (for debugging/visualization)
    - label: Human-readable name (for debugging/visualization)
    
    EXAMPLE:
    --------
    # Create values
    x = Value(2.0, label="x")
    y = Value(3.0, label="y")
    
    # Compute (remembers the computation graph)
    z = x * y + x
    
    # Calculate gradients automatically
    z.backward()
    
    # Access gradients
    print(f"dz/dx = {x.grad}")  # How much z changes when x changes
    print(f"dz/dy = {y.grad}")  # How much z changes when y changes
    """
    
    def __init__(self, data, _children=(), op="", label=""):
        """
        Initialize a Value object.
        
        Args:
            data (float): The actual number this Value represents
                         Example: 3.14, -2.5, 100.0
            
            _children (tuple): Parent Values that were used to create this one
                              Example: For c = a + b, children are (a, b)
                              Note: Leading underscore means "internal use only"
            
            op (str): Operation that created this Value
                     Example: "+", "*", "tanh", etc.
                     Used for: Debugging and visualization
            
            label (str): Human-readable name for this Value
                        Example: "learning_rate", "loss", "prediction"
                        Used for: Debugging and visualization
        
        WHAT HAPPENS HERE:
        ------------------
        1. Store the actual number (data)
        2. Initialize gradient to 0 (we'll calculate it later)
        3. Create empty backward function (we'll fill this in operations)
        4. Store parent values (for building computation graph)
        5. Remember the operation (for visualization)
        6. Store the label (for human readability)
        
        COMPUTATION GRAPH:
        ------------------
        Every Value remembers its parents, forming a directed acyclic graph (DAG).
        
        Example: z = (x + y) * w
        
            x(2)  y(3)
             \    /
              +(5)    w(4)
                \     /
                 *(20)
                   ↓
                  z(20)
        
        This graph is used during backward() to calculate gradients.
        """
        
        # The actual number this Value represents
        # If data is already a Value, extract its underlying float
        # This prevents double-wrapping: Value(Value(5.0))
        if isinstance(data, Value):
            self.data = data.data
        else:
            self.data = data
        
        # The gradient: ∂(output)/∂(this value)
        # Initially 0, calculated during backward pass
        # Tells us: "if I change this value by 1, output changes by grad"
        self.grad = 0.0
        
        # Function to propagate gradients backward
        # Default: do nothing (for leaf nodes like inputs)
        # Operations will override this
        self._backward = lambda: None
        
        # Set of parent Values that created this Value
        # Example: for c = a + b, _prev = {a, b}
        # Used to traverse the computation graph backward
        self._prev = set(_children)
        
        # Operation that created this Value (for debugging/visualization)
        # Examples: "+", "*", "tanh", "ReLU"
        self.op = op
        
        # Human-readable label (for debugging/visualization)
        # Examples: "loss", "prediction", "weight_1"
        self.label = label

    def __str__(self):
        """
        Convert Value to string (for printing).
        
        Usage: print(value) or str(value)
        
        Returns just the data, not the gradient.
        """
        return str(self.data)

    def __repr__(self):
        """
        Developer-friendly representation of Value.
        
        Usage: repr(value) or when you type the variable in Python shell
        
        Shows both data and gradient for debugging.
        Example output: "Value(data=5.0, grad=2.0)"
        """
        return f"Value(data={self.data}, grad={self.grad})"

    def __eq__(self, other):
        """
        Check if two Values are equal (based on data).
        
        Usage: value1 == value2
        
        Note: Only compares data, not gradients or graph structure.
        """
        return self.data == other.data

    def __ne__(self, other):
        """
        Check if two Values are not equal.
        
        Usage: value1 != value2
        """
        return self.data != other.data
    
    def __hash__(self):
        """
        Make Value hashable (can be used in sets/dicts).
        
        Uses object identity (memory address) as hash.
        This means each Value object is unique, even if data is same.
        
        WHY: We need to store Values in sets for graph traversal.
        """
        return id(self)

    def __add__(self, other):
        """
        Addition: self + other
        
        Usage: c = a + b
        
        FORWARD PASS:
        -------------
        Simply add the numbers: c.data = a.data + b.data
        
        BACKWARD PASS:
        --------------
        Gradient flows equally to both inputs.
        
        Mathematical rule: If c = a + b, then:
            ∂c/∂a = 1  (changing a by 1 changes c by 1)
            ∂c/∂b = 1  (changing b by 1 changes c by 1)
        
        Chain rule application:
            a.grad += c.grad × (∂c/∂a) = c.grad × 1 = c.grad
            b.grad += c.grad × (∂c/∂b) = c.grad × 1 = c.grad
        
        EXAMPLE:
        --------
        a = Value(2.0)
        b = Value(3.0)
        c = a + b       # c.data = 5.0
        c.backward()    # Calculate gradients
        # Result: a.grad = 1.0, b.grad = 1.0
        """
        
        # Forward pass: create output Value with sum
        # Remember: this Value was created from (self, other) using "+"
        out = Value(self.data + other.data, _children=(self, other), op="+")
        
        # Define backward pass function (for gradient calculation)
        def _backward():
            # Gradient from output flows equally to both inputs
            # += because a value might be used multiple times
            # (gradients accumulate from all uses)
            self.grad += out.grad   # ∂out/∂self = 1
            other.grad += out.grad  # ∂out/∂other = 1
        
        # Attach backward function to output
        out._backward = _backward
        
        return out
    
    def __mul__(self, other):
        """
        Multiplication: self * other
        
        Usage: c = a * b
        
        FORWARD PASS:
        -------------
        Multiply the numbers: c.data = a.data * b.data
        
        BACKWARD PASS:
        --------------
        Each input's gradient is the OTHER input's value.
        
        Mathematical rule: If c = a * b, then:
            ∂c/∂a = b  (changing a by 1 changes c by b)
            ∂c/∂b = a  (changing b by 1 changes c by a)
        
        Chain rule application:
            a.grad += c.grad × (∂c/∂a) = c.grad × b
            b.grad += c.grad × (∂c/∂b) = c.grad × a
        
        INTUITION:
        ----------
        If you double one input, output doubles (scaled by other input).
        The gradient reflects this scaling relationship.
        
        EXAMPLE:
        --------
        a = Value(3.0)
        b = Value(4.0)
        c = a * b       # c.data = 12.0
        c.backward()
        # Result: a.grad = 4.0, b.grad = 3.0
        # Meaning: increasing a by 1 increases c by 4
        #          increasing b by 1 increases c by 3
        """
        
        # Forward pass: multiply the values
        out = Value(self.data * other.data, _children=(self, other), op="*")
        
        # Define backward pass
        def _backward():
            # Each input's gradient = other input's value × output gradient
            self.grad += other.data * out.grad  # ∂out/∂self = other.data
            other.grad += self.data * out.grad  # ∂out/∂other = self.data
        
        out._backward = _backward
        
        return out
    
    def __truediv__(self, other):
        """
        Division: self / other
        
        Usage: c = a / b
        
        FORWARD PASS:
        -------------
        Divide the numbers: c.data = a.data / b.data
        
        BACKWARD PASS:
        --------------
        Gradient follows quotient rule.
        
        Mathematical rule: If c = a / b, then:
            ∂c/∂a = 1/b     (increasing a increases c proportionally)
            ∂c/∂b = -a/b²   (increasing b decreases c, inverse square)
        
        INTUITION:
        ----------
        - Numerator (a): gradient is 1/denominator
        - Denominator (b): gradient is negative (inverse relationship)
          and scales by 1/b² (larger denominator = smaller gradient)
        
        EXAMPLE:
        --------
        a = Value(10.0)
        b = Value(2.0)
        c = a / b       # c.data = 5.0
        c.backward()
        # Result: a.grad = 0.5, b.grad = -2.5
        """
        
        # Forward pass: divide
        out = Value(self.data / other.data, _children=(self, other), op="/")
        
        def _backward():
            # Quotient rule
            self.grad += (1 / other.data) * out.grad           # ∂out/∂self
            other.grad += (-self.data / (other.data ** 2)) * out.grad  # ∂out/∂other
        
        out._backward = _backward
        
        return out
    
    def __sub__(self, other):
        """
        Subtraction: self - other
        
        Usage: c = a - b
        
        FORWARD PASS:
        -------------
        Subtract: c.data = a.data - b.data
        
        BACKWARD PASS:
        --------------
        Gradient flows positively to first input, negatively to second.
        
        Mathematical rule: If c = a - b, then:
            ∂c/∂a = +1  (increasing a increases c)
            ∂c/∂b = -1  (increasing b decreases c)
        
        EXAMPLE:
        --------
        a = Value(5.0)
        b = Value(2.0)
        c = a - b       # c.data = 3.0
        c.backward()
        # Result: a.grad = 1.0, b.grad = -1.0
        """
        
        # Forward pass: subtract
        out = Value(self.data - other.data, _children=(self, other), op="-")
        
        def _backward():
            self.grad += out.grad      # ∂out/∂self = +1
            other.grad += -out.grad    # ∂out/∂other = -1
        
        out._backward = _backward
        
        return out
    
    def __pow__(self, other):
        """
        Power/Exponentiation: self ** other
        
        Usage: c = a ** b  (means a^b)
        
        FORWARD PASS:
        -------------
        Raise to power: c.data = a.data ** b.data
        
        BACKWARD PASS:
        --------------
        Uses power rule and exponential derivative.
        
        Mathematical rules: If c = a^b, then:
            ∂c/∂a = b × a^(b-1)        (power rule)
            ∂c/∂b = a^b × ln(a)        (exponential derivative)
        
        INTUITION:
        ----------
        - Base (a): gradient follows power rule from calculus
        - Exponent (b): gradient involves logarithm
        
        EXAMPLE:
        --------
        a = Value(2.0)
        b = Value(3.0)
        c = a ** b      # c.data = 8.0 (2^3)
        c.backward()
        # a.grad ≈ 12.0  (3 × 2^2 = 12)
        # b.grad ≈ 5.54  (8 × ln(2) ≈ 5.54)
        """
        
        # Forward pass: exponentiation
        out = Value(self.data ** other.data, _children=(self, other), op="**")
        
        def _backward():
            # Power rule: ∂(a^b)/∂a = b × a^(b-1)
            self.grad += (other.data * self.data ** (other.data - 1)) * out.grad
            
            # Exponential derivative: ∂(a^b)/∂b = a^b × ln(a)
            # Only calculate if base is positive (log is only defined for positive numbers)
            import math
            if self.data > 0:
                other.grad += (self.data ** other.data * math.log(self.data)) * out.grad
        
        out._backward = _backward
        
        return out
    
    def __neg__(self):
        """
        Negation: -self
        
        Usage: b = -a
        
        Implemented as: -a = a * (-1)
        
        EXAMPLE:
        --------
        a = Value(5.0)
        b = -a          # b.data = -5.0
        b.backward()
        # a.grad = -1.0
        """
        # Simply multiply by -1
        return self * Value(-1)
    
    def tanh(self):
        """
        Hyperbolic tangent activation function (convenience method).
        
        This method delegates to the Activation.tanh() function for
        better code organization. The implementation is in activations.py.
        
        Usage: b = a.tanh()
        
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
        - Zero-centered (mean output is 0)
        - Smooth gradient (good for learning)
        - Popular in RNNs and older networks
        
        BACKWARD PASS:
        --------------
        Mathematical rule: If y = tanh(x), then:
            dy/dx = 1 - tanh²(x) = 1 - y²
        
        This is beautiful! The gradient depends only on the output:
            gradient = 1 - (output)²
        
        GRADIENT BEHAVIOR:
        ------------------
        - When |output| ≈ 0: gradient ≈ 1 (steep, learns fast)
        - When |output| ≈ 1: gradient ≈ 0 (flat, learns slowly)
        This is called "vanishing gradient" at extremes.
        
        EXAMPLE:
        --------
        x = Value(0.5)
        y = x.tanh()    # y.data ≈ 0.46
        y.backward()
        # x.grad ≈ 0.79  (1 - 0.46² ≈ 0.79)
        
        Note:
            See activations.py for full implementation details and more
            activation function options (sigmoid, leaky_relu, etc.)
        """
        # Import here to avoid circular imports
        from activations import Activation
        # Delegate to Activation.tanh() which contains the full implementation
        return Activation.tanh(self)
    
    def relu(self):
        """
        ReLU (Rectified Linear Unit) activation function (convenience method).
        
        This method delegates to the Activation.relu() function for
        better code organization. The implementation is in activations.py.
        
        Usage: b = a.relu()
        
        WHAT IS RELU?
        -------------
        ReLU(x) = max(0, x)
        - Keeps positive values unchanged
        - Zeros out negative values
        
        Simple rule:
            If x > 0: output = x
            If x ≤ 0: output = 0
        
        WHY USE IT?
        -----------
        - Very simple and fast (just one comparison)
        - Doesn't saturate for positive values (no vanishing gradient)
        - Sparse activation (many neurons output 0)
        - Default choice for modern deep networks
        - Works great in practice!
        
        BACKWARD PASS:
        --------------
        Gradient rule:
            If x > 0: gradient = 1 (pass through)
            If x ≤ 0: gradient = 0 (block)
        
        ReLU acts like a gate:
        - Open for positive values (gradient flows)
        - Closed for negative values (gradient stops)
        
        PROBLEM:
        --------
        "Dying ReLU": If a neuron always outputs negative values,
        gradient is always 0, so it never learns. The neuron is "dead".
        
        Solutions: LeakyReLU, ELU, etc. (see activations.py)
        
        EXAMPLE:
        --------
        x = Value(2.0)
        y = x.relu()    # y.data = 2.0
        y.backward()
        # x.grad = 1.0 (positive input, gradient passes through)
        
        x = Value(-2.0)
        y = x.relu()    # y.data = 0.0
        y.backward()
        # x.grad = 0.0 (negative input, gradient is blocked)
        
        Note:
            See activations.py for full implementation details and more
            activation function options (sigmoid, leaky_relu, etc.)
        """
        # Import here to avoid circular imports
        from activations import Activation
        # Delegate to Activation.relu() which contains the full implementation
        return Activation.relu(self)
    
    def backward(self):
        """
        Compute gradients for all Values in the computation graph.
        
        This is the HEART of automatic differentiation!
        
        Usage: 
            output.backward()  # Calculate all gradients
        
        WHAT HAPPENS:
        -------------
        1. Build topological order of computation graph
        2. Set output gradient to 1.0 (by definition)
        3. Propagate gradients backward through the graph
        
        TOPOLOGICAL SORT:
        -----------------
        We need to process nodes in reverse order of computation.
        
        Example: z = (x + y) * w
        
        Forward order:  x, y → (x+y) → w → z
        Backward order: z → (x+y), w → x, y
        
        We must calculate z's gradient before (x+y)'s gradient.
        
        GRADIENT INITIALIZATION:
        ------------------------
        output.grad = 1.0
        
        Why? By definition: ∂(output)/∂(output) = 1
        Think: "How much does output change when output changes? By 1!"
        
        GRADIENT PROPAGATION:
        ---------------------
        For each node (in reverse topological order):
            Call its _backward() function
            This updates parent nodes' gradients
        
        CHAIN RULE:
        -----------
        The magic happens through the chain rule.
        
        Example: z = f(y), y = g(x)
        
        ∂z/∂x = (∂z/∂y) × (∂y/∂x)
                 ↑         ↑
            z.grad    calculated by y._backward()
        
        Each _backward() applies one link of the chain.
        
        EXAMPLE:
        --------
        # Build expression
        x = Value(2.0, label="x")
        y = Value(3.0, label="y")
        z = x * y + x    # z = 2*3 + 2 = 8
        
        # Calculate gradients
        z.backward()
        
        # Results:
        print(x.grad)  # 4.0 (dz/dx = y + 1 = 3 + 1 = 4)
        print(y.grad)  # 2.0 (dz/dy = x = 2)
        
        GRADIENT ACCUMULATION:
        ----------------------
        If a value is used multiple times, gradients ADD UP.
        
        Example: z = x * x
        
        ∂z/∂x = ∂(x*x)/∂x = 2x (not x!)
        
        Why? x affects z through TWO paths:
        - As first x: contributes x
        - As second x: contributes x
        - Total: x + x = 2x ✓
        
        Our implementation handles this automatically with +=
        """
        
        # Step 1: Topological sort (get reverse computation order)
        topo = []       # Will store nodes in topological order
        visited = set() # Track which nodes we've processed
        
        def build_topo(v):
            """
            Recursively build topological order using DFS.
            
            Key insight: Add a node AFTER all its children.
            This ensures we process dependencies before dependents.
            """
            if v not in visited:
                visited.add(v)
                # First, recursively process all parents
                for child in v._prev:
                    build_topo(child)
                # Then, add this node (after all its parents)
                topo.append(v)
        
        # Build topological order starting from output
        build_topo(self)
        
        # Step 2: Initialize output gradient
        # By definition: ∂(self)/∂(self) = 1.0
        self.grad = 1.0
        
        # Step 3: Backward pass (propagate gradients)
        # Process nodes in REVERSE topological order
        # (This is reverse chronological order of computation)
        for v in reversed(topo):
            # Call this node's backward function
            # This updates gradients of parent nodes
            v._backward()
