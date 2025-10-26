"""
ERROR/LOSS FUNCTIONS MODULE
============================

This module provides loss functions for measuring prediction error.

WHAT ARE LOSS FUNCTIONS?
-------------------------
Loss functions (also called error functions or cost functions) measure how
wrong our predictions are. They take predicted values and actual values,
and return a single number representing the total error.

REAL-WORLD ANALOGY:
-------------------
Imagine you're a weather forecaster:
- You predict: "It will be 75°F tomorrow"
- Reality: It's actually 70°F
- Error: 5°F difference

But how do we measure the error?
- Squared error: 5² = 25 (penalizes large errors heavily)
- Absolute error: |5| = 5 (treats all errors equally)
- Huber: Combination (smooth for small errors, robust for large)

THE ROLE IN LEARNING:
----------------------
The loss function guides learning:
1. Calculate predictions: Y' = model(X)
2. Calculate loss: error = loss_function(Y', Y)
3. Calculate gradients: ∂loss/∂parameters
4. Update parameters to reduce loss
5. Repeat!

Lower loss = Better predictions = Better model

CHOOSING A LOSS FUNCTION:
--------------------------
Different problems need different loss functions:

• Regression (predicting numbers):
  - MSE: Default choice, smooth gradients
  - MAE: When data has outliers
  - Huber: Best of both worlds

• Classification (predicting categories):
  - Cross-Entropy: For probabilities
  - Hinge Loss: For SVMs

• Custom: Design your own for specific needs!

KEY PROPERTIES:
---------------
A good loss function should:
1. Be zero when predictions are perfect
2. Increase as predictions get worse
3. Be differentiable (for gradient calculation)
4. Match your problem's requirements

MATHEMATICAL NOTATION:
----------------------
Given:
- ŷ (y-hat): Predictions
- y: Actual targets
- n: Number of samples

MSE: L = (1/n) × Σ(ŷ - y)²
MAE: L = (1/n) × Σ|ŷ - y|
Huber: L = MSE for small errors, MAE for large errors
"""

from value import Value


# ============================================================================
# REGRESSION LOSS FUNCTIONS
# ============================================================================

def mean_squared_error(predictions, targets):
    """
    Mean Squared Error (MSE) - Most Popular Loss Function
    
    Formula: MSE = (1/n) × Σ(prediction - target)²
    
    WHAT IS MSE?
    ------------
    MSE squares the difference between predictions and targets,
    then averages across all samples.
    
    WHY SQUARE THE ERROR?
    ---------------------
    1. Makes all errors positive (so they don't cancel out)
    2. Penalizes large errors more than small ones
    3. Smooth gradient everywhere (good for optimization)
    4. Mathematically convenient (differentiable everywhere)
    
    WHEN TO USE:
    ------------
    • Default choice for regression problems
    • When you want to heavily penalize large errors
    • When data doesn't have extreme outliers
    • When you need smooth gradients
    
    ADVANTAGES:
    -----------
    ✓ Smooth and differentiable everywhere
    ✓ Heavily penalizes large errors
    ✓ Well-understood mathematically
    ✓ Fast to compute
    
    DISADVANTAGES:
    --------------
    ✗ Sensitive to outliers (they get squared!)
    ✗ Not in same units as targets (squared units)
    ✗ Can be dominated by a few large errors
    
    GRADIENT BEHAVIOR:
    ------------------
    ∂MSE/∂prediction = 2 × (prediction - target) / n
    
    - Gradient is proportional to error
    - Large errors → Large gradients → Big updates
    - Small errors → Small gradients → Small updates
    
    EXAMPLE:
    --------
    >>> predictions = [Value(2.0), Value(3.0)]
    >>> targets = [Value(2.5), Value(2.8)]
    >>> loss = mean_squared_error(predictions, targets)
    >>> # (2.0-2.5)² + (3.0-2.8)² = 0.25 + 0.04 = 0.29
    >>> # MSE = 0.29 / 2 = 0.145
    >>> print(loss.data)
    0.145
    
    REAL-WORLD USE CASES:
    ---------------------
    • House price prediction
    • Temperature forecasting
    • Stock price prediction
    • Any continuous value prediction
    
    Args:
        predictions (list of Value): Model predictions
        targets (list of Value): Actual target values
    
    Returns:
        Value: The mean squared error (scalar)
    
    Raises:
        AssertionError: If predictions and targets have different lengths
    """
    
    assert len(predictions) == len(targets), \
        f"Length mismatch: {len(predictions)} predictions vs {len(targets)} targets"
    
    # Calculate (prediction - target)² for each data point
    squared_errors = []
    for pred, target in zip(predictions, targets):
        # Step 1: Calculate error (difference)
        error = pred - target
        
        # Step 2: Square the error
        # This makes all errors positive and penalizes large errors
        squared_error = error ** Value(2.0)
        
        squared_errors.append(squared_error)
    
    # Step 3: Sum all squared errors
    total_error = squared_errors[0]
    for se in squared_errors[1:]:
        total_error = total_error + se
    
    # Step 4: Divide by number of samples to get mean
    n = len(predictions)
    mse = total_error * Value(1.0 / n)
    
    return mse


def mean_absolute_error(predictions, targets):
    """
    Mean Absolute Error (MAE) - Robust to Outliers
    
    Formula: MAE = (1/n) × Σ|prediction - target|
    
    WHAT IS MAE?
    ------------
    MAE takes the absolute value of differences between predictions
    and targets, then averages across all samples.
    
    WHY ABSOLUTE VALUE?
    -------------------
    1. Makes all errors positive (like squaring)
    2. Treats all errors equally (no squaring penalty)
    3. More intuitive (same units as targets)
    4. Robust to outliers
    
    WHEN TO USE:
    ------------
    • When data has outliers
    • When all errors should be weighted equally
    • When you want interpretable error metric
    • When MSE is too sensitive to outliers
    
    ADVANTAGES:
    -----------
    ✓ Robust to outliers
    ✓ Same units as targets (interpretable)
    ✓ All errors weighted equally
    ✓ More intuitive than MSE
    
    DISADVANTAGES:
    --------------
    ✗ Not differentiable at zero (gradient undefined)
    ✗ Can lead to slow convergence
    ✗ Gradient doesn't scale with error size
    
    GRADIENT BEHAVIOR:
    ------------------
    ∂MAE/∂prediction = sign(prediction - target) / n
    
    - Gradient is constant (always ±1/n)
    - Same gradient for large and small errors
    - Can lead to oscillations near minimum
    
    LIMITATION:
    -----------
    Pure absolute value |x| is not differentiable at x=0.
    We approximate it as: sqrt(x² + ε) where ε is very small.
    This makes it smooth everywhere while being very close to |x|.
    
    EXAMPLE:
    --------
    >>> predictions = [Value(2.0), Value(5.0)]
    >>> targets = [Value(2.5), Value(2.8)]
    >>> loss = mean_absolute_error(predictions, targets)
    >>> # |2.0-2.5| + |5.0-2.8| = 0.5 + 2.2 = 2.7
    >>> # MAE = 2.7 / 2 = 1.35
    >>> print(loss.data)
    1.35
    
    REAL-WORLD USE CASES:
    ---------------------
    • Sales forecasting (outliers common)
    • Traffic prediction (extreme values possible)
    • Medical measurements (outlier-prone)
    • Any domain with unreliable data points
    
    COMPARISON TO MSE:
    ------------------
    Dataset: [1, 2, 3, 100] vs targets [1, 2, 3, 4]
    
    MSE: (0² + 0² + 0² + 96²)/4 = 2304 (dominated by outlier!)
    MAE: (0 + 0 + 0 + 96)/4 = 24 (much more reasonable)
    
    Args:
        predictions (list of Value): Model predictions
        targets (list of Value): Actual target values
    
    Returns:
        Value: The mean absolute error
    
    Raises:
        AssertionError: If predictions and targets have different lengths
    """
    
    assert len(predictions) == len(targets), \
        f"Length mismatch: {len(predictions)} predictions vs {len(targets)} targets"
    
    # Calculate |prediction - target| for each point
    absolute_errors = []
    for pred, target in zip(predictions, targets):
        # Step 1: Calculate error
        error = pred - target
        
        # Step 2: Approximate absolute value
        # |x| ≈ sqrt(x² + ε) for numerical stability
        # This is differentiable everywhere (including at 0)
        epsilon = Value(1e-8)  # Small constant to avoid division by zero
        abs_error = ((error ** Value(2.0)) + epsilon) ** Value(0.5)
        
        absolute_errors.append(abs_error)
    
    # Step 3: Sum all absolute errors
    total_error = absolute_errors[0]
    for ae in absolute_errors[1:]:
        total_error = total_error + ae
    
    # Step 4: Average across samples
    n = len(predictions)
    mae = total_error * Value(1.0 / n)
    
    return mae


def huber_loss(predictions, targets, delta=1.0):
    """
    Huber Loss - Combines MSE and MAE (Best of Both Worlds)
    
    Formula:
        if |error| ≤ δ:  loss = 0.5 × error²       (MSE behavior)
        if |error| > δ:  loss = δ × (|error| - 0.5×δ)  (MAE behavior)
    
    WHAT IS HUBER LOSS?
    -------------------
    Huber loss acts like MSE for small errors (smooth gradients)
    and like MAE for large errors (robust to outliers).
    
    It's a smooth transition between the two!
    
    WHY HUBER?
    ----------
    1. Smooth gradients for small errors (like MSE)
    2. Robust to outliers for large errors (like MAE)
    3. Differentiable everywhere
    4. Tunable threshold (delta parameter)
    
    THE DELTA PARAMETER:
    --------------------
    δ (delta) controls the transition point:
    - Small δ: More MAE-like (robust, less smooth)
    - Large δ: More MSE-like (smooth, less robust)
    - Typical: δ = 1.0
    
    WHEN TO USE:
    ------------
    • When you have outliers but want smooth gradients
    • When you want robustness without losing smoothness
    • Default choice for many modern systems
    • When MSE is too sensitive but MAE is too coarse
    
    ADVANTAGES:
    -----------
    ✓ Combines benefits of MSE and MAE
    ✓ Differentiable everywhere
    ✓ Robust to outliers
    ✓ Smooth gradients
    ✓ Tunable behavior via delta
    
    DISADVANTAGES:
    --------------
    ✗ One extra hyperparameter (delta)
    ✗ Slightly more complex than MSE/MAE
    ✗ Less intuitive
    
    GRADIENT BEHAVIOR:
    ------------------
    For small errors (|error| ≤ δ):
        ∂L/∂prediction = error  (proportional to error)
    
    For large errors (|error| > δ):
        ∂L/∂prediction = δ × sign(error)  (constant)
    
    IMPLEMENTATION NOTE:
    --------------------
    We use a smooth approximation: loss = sqrt(error² + δ²) - δ
    This is differentiable everywhere and closely approximates Huber loss.
    
    EXAMPLE:
    --------
    >>> predictions = [Value(2.0), Value(10.0)]  # Second is outlier
    >>> targets = [Value(2.1), Value(3.0)]
    >>> loss = huber_loss(predictions, targets, delta=1.0)
    >>> # Small error (0.1): Uses MSE-like behavior
    >>> # Large error (7.0): Uses MAE-like behavior
    
    REAL-WORLD USE CASES:
    ---------------------
    • Robotics (sensor noise + outliers)
    • Financial forecasting (normal variation + black swans)
    • Reinforcement learning (standard in many algorithms)
    • Any problem with both noise and outliers
    
    COMPARISON:
    -----------
    Error = 0.5:  MSE=0.25,  MAE=0.5,  Huber≈0.25  (like MSE)
    Error = 5.0:  MSE=25.0,  MAE=5.0,  Huber≈5.0   (like MAE)
    
    Args:
        predictions (list of Value): Model predictions
        targets (list of Value): Actual target values
        delta (float): Threshold between MSE and MAE behavior (default: 1.0)
    
    Returns:
        Value: The Huber loss
    
    Raises:
        AssertionError: If predictions and targets have different lengths
    """
    
    assert len(predictions) == len(targets), \
        f"Length mismatch: {len(predictions)} predictions vs {len(targets)} targets"
    
    losses = []
    delta_val = Value(delta)
    
    for pred, target in zip(predictions, targets):
        # Step 1: Calculate error
        error = pred - target
        
        # Step 2: Calculate Huber loss
        # We use smooth approximation: sqrt(error² + δ²) - δ
        # This is differentiable everywhere and approximates true Huber
        
        error_sq = error ** Value(2.0)
        delta_sq = delta_val ** Value(2.0)
        
        # Smooth approximation of Huber loss
        loss = (error_sq + delta_sq) ** Value(0.5) - delta_val
        
        losses.append(loss)
    
    # Step 3: Average across all samples
    total_loss = losses[0]
    for l in losses[1:]:
        total_loss = total_loss + l
    
    n = len(predictions)
    return total_loss * Value(1.0 / n)


def custom_loss_example(predictions, targets):
    """
    Example: Custom Loss Function (Asymmetric Loss)
    
    This demonstrates how to create your own custom loss function.
    
    WHAT IS THIS?
    -------------
    An asymmetric loss function that penalizes under-predictions
    more heavily than over-predictions.
    
    USE CASE: Stock Price Prediction
    ---------------------------------
    • Over-predicting (predicting high, actual low): Small penalty
      → False alarm: You don't buy, but you could have
      
    • Under-predicting (predicting low, actual high): Large penalty
      → Missed opportunity: You miss out on profits!
    
    Missing opportunities hurts more than false alarms.
    
    FORMULA (Conceptual):
    ---------------------
    if pred < target: loss = 2 × (target - pred)²  (double penalty!)
    if pred ≥ target: loss = (target - pred)²       (normal penalty)
    
    HOW TO CREATE CUSTOM LOSS:
    ---------------------------
    1. Define what "error" means for your problem
    2. Use only Value operations (for autodiff)
    3. Return a single Value (the loss)
    4. Ensure it's differentiable (avoid if/else on data)
    5. Test that gradients work: loss.backward()
    
    REQUIREMENTS:
    -------------
    ✓ Must use Value operations: +, -, *, /, **
    ✓ Should be 0 when predictions are perfect
    ✓ Should increase as predictions get worse
    ✓ Must be differentiable (for gradient calculation)
    ✓ Avoid Python if/else based on data values
    
    EXAMPLE USE CASES FOR CUSTOM LOSS:
    -----------------------------------
    • Asymmetric costs (some errors matter more)
    • Domain-specific constraints
    • Combining multiple objectives
    • Special business requirements
    
    Args:
        predictions (list of Value): Model predictions
        targets (list of Value): Actual target values
    
    Returns:
        Value: The custom loss
    
    Note:
        This is a simplified example. Real asymmetric loss would
        use smooth approximations of the asymmetry condition.
    """
    
    assert len(predictions) == len(targets), \
        f"Length mismatch: {len(predictions)} predictions vs {len(targets)} targets"
    
    losses = []
    
    for pred, target in zip(predictions, targets):
        # Calculate squared error
        error = pred - target
        squared_error = error ** Value(2.0)
        
        # In a real implementation, you'd add asymmetry here
        # For example, using smooth functions to weight errors differently
        # based on their sign
        
        # Simplified version: Just squared error
        # (You can extend this with your custom logic!)
        losses.append(squared_error)
    
    # Average
    total = losses[0]
    for l in losses[1:]:
        total = total + l
    
    return total * Value(1.0 / len(predictions))


# ============================================================================
# LOSS FUNCTION UTILITIES
# ============================================================================

def get_loss_function(name):
    """
    Get a loss function by name.
    
    Convenience function to retrieve loss functions by string name.
    
    Args:
        name (str): Name of the loss function
            Options: 'mse', 'mae', 'huber', 'custom'
    
    Returns:
        function: The corresponding loss function
    
    Example:
        >>> loss_fn = get_loss_function('mse')
        >>> loss = loss_fn(predictions, targets)
    
    Raises:
        ValueError: If loss function name is not recognized
    """
    
    loss_functions = {
        'mse': mean_squared_error,
        'mae': mean_absolute_error,
        'huber': huber_loss,
        'custom': custom_loss_example,
    }
    
    if name.lower() not in loss_functions:
        available = ', '.join(loss_functions.keys())
        raise ValueError(f"Unknown loss function: {name}. Available: {available}")
    
    return loss_functions[name.lower()]