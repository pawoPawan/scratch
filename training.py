"""
TRAINING MODULE - Generic Training Functions
=============================================

This module provides reusable training functions for machine learning models.

IT ALL STARTS WITH: Y = MX + C

The fundamental equation of linear regression:
- Y: Output (what we want to predict)
- M: Slope/Weight (what we learn)
- X: Input (what we have)
- C: Intercept/Bias (what we learn)

THE LEARNING PROCESS:
---------------------
1. Initialize parameters (random guess)
2. Make predictions using current parameters
3. Calculate error between predictions and targets
4. Use gradients to figure out how to adjust parameters
5. Update parameters to reduce error
6. Repeat until error is small enough!

USAGE EXAMPLE:
--------------
```python
from training import train_model
from mlp import MLP
from value import Value
from error import mean_squared_error

# Create model
model = MLP(nin=3, nouts=[4, 1])

# Prepare data
X_train = [[Value(1.0), Value(2.0), Value(3.0)], ...]
y_train = [Value(1.0), ...]

# Train
history = train_model(
    model=model,
    X_train=X_train,
    y_train=y_train,
    loss_function=mean_squared_error,
    learning_rate=0.01,
    epochs=100,
    verbose=True
)
```
"""

from value import Value
from error import mean_squared_error


def train_model(
    model,
    X_train,
    y_train,
    loss_function=None,
    learning_rate=0.01,
    epochs=100,
    batch_size=None,
    shuffle=True,
    verbose=True,
    print_every=10,
    visualizer=None
):
    """
    Generic training function for any model with learnable parameters.
    
    This is the CORE of machine learning: iteratively improve model parameters
    to minimize prediction error.
    
    Args:
        model: Model with parameters() method and __call__ for predictions
               Can be an MLP, or any custom model
               
        X_train (list): Training inputs
                       Format: List of input samples
                       - For single input: [[Value(x1)], [Value(x2)], ...]
                       - For multiple inputs: [[Value(x1), Value(x2)], ...]
        
        y_train (list): Training targets
                       Format: List of Value objects [Value(y1), Value(y2), ...]
        
        loss_function (callable, optional): Loss function to minimize
                                           Takes (predictions, targets) as args
                                           Returns a single Value (the loss)
                                           Default: mean_squared_error
                                           
        learning_rate (float): Step size for gradient descent
                              - Too high: Training unstable, overshoots
                              - Too low: Training slow, gets stuck
                              - Typical: 0.001 to 0.1
                              Default: 0.01
        
        epochs (int): Number of complete passes through the training data
                     More epochs = more learning (but risk overfitting)
                     Default: 100
        
        batch_size (int, optional): Number of samples per batch
                                   - None: Use full batch (all samples at once)
                                   - 1: Stochastic Gradient Descent (SGD) - one sample at a time
                                   - 2-512: Mini-batch - balance between speed and stability
                                   - Common choices: 16, 32, 64, 128
                                   Default: None (full batch)
        
        shuffle (bool): Whether to shuffle training data at the start of each epoch
                       Recommended: True for better generalization
                       Default: True
        
        verbose (bool): Whether to print training progress
                       Default: True
        
        print_every (int): Print progress every N epochs (if verbose=True)
                          Default: 10
        
        visualizer: Optional LiveTrainingVisualizer instance for real-time visualization
                   If provided, will update visualization during training
                   Default: None (no visualization)
    
    Returns:
        dict: Training history containing:
            - 'loss_history': List of average loss values per epoch
            - 'final_loss': Final loss value
            - 'epochs_trained': Number of epochs completed
            - 'batches_per_epoch': Number of batches per epoch
    
    Example 1 - Full Batch Training:
        >>> history = train_model(
        ...     model=model,
        ...     X_train=X_train,
        ...     y_train=y_train,
        ...     loss_function=mean_squared_error,
        ...     learning_rate=0.5,
        ...     epochs=100,
        ...     batch_size=None  # Process all samples at once
        ... )
    
    Example 2 - Mini-Batch Training:
        >>> history = train_model(
        ...     model=model,
        ...     X_train=X_train,
        ...     y_train=y_train,
        ...     loss_function=mean_squared_error,
        ...     learning_rate=0.5,
        ...     epochs=100,
        ...     batch_size=32,  # Process 32 samples at a time
        ...     shuffle=True     # Shuffle data each epoch
        ... )
    
    Example 3 - Stochastic Gradient Descent (SGD):
        >>> history = train_model(
        ...     model=model,
        ...     X_train=X_train,
        ...     y_train=y_train,
        ...     loss_function=mean_squared_error,
        ...     learning_rate=0.01,
        ...     epochs=100,
        ...     batch_size=1,  # Process one sample at a time
        ...     shuffle=True
        ... )
    
    How It Works:
        FULL BATCH (batch_size=None):
        1. FORWARD PASS: Model makes predictions for ALL training samples
        2. LOSS CALCULATION: Compare predictions with actual targets
        3. BACKWARD PASS: Calculate gradients (how to improve)
        4. PARAMETER UPDATE: Adjust weights using gradient descent
        5. REPEAT: Do this for 'epochs' iterations
        
        MINI-BATCH (batch_size=32):
        1. Shuffle data (if shuffle=True)
        2. Split data into batches of size 32
        3. For each batch:
           - FORWARD PASS: Predictions for batch samples
           - LOSS CALCULATION: Loss for this batch
           - BACKWARD PASS: Calculate gradients
           - PARAMETER UPDATE: Update weights
        4. After all batches processed = 1 epoch complete
        5. REPEAT: Do this for 'epochs' iterations
    
    Batch Training Benefits:
        - Faster convergence: More frequent weight updates
        - Better generalization: Noisy gradients help escape local minima
        - Memory efficient: Process smaller chunks of data
        - Parallelization: Can process batches on GPU efficiently
    
    Batch Size Guidelines:
        - Full Batch (None): Stable but slow, good for small datasets (<1000 samples)
        - Mini-Batch (32-128): Best balance, most commonly used
        - SGD (1): Very noisy, requires careful tuning, rarely used
    
    Mathematical View:
        For each epoch:
            For each batch:
                predictions = model(X_batch)
                loss = loss_function(predictions, y_batch)
                
                For each parameter θ:
                    gradient = ∂loss/∂θ
                    θ_new = θ_old - learning_rate × gradient
    
    Notes:
        - All inputs must be Value objects for automatic differentiation
        - Model must have a parameters() method returning all learnable params
        - Loss function must return a single Value object
        - Gradients are automatically calculated via loss.backward()
        - With batching, each epoch may involve multiple weight updates
    """
    
    # Default to MSE if no loss function provided
    if loss_function is None:
        loss_function = mean_squared_error
    
    # Validate inputs
    if not hasattr(model, 'parameters'):
        raise TypeError("Model must have a parameters() method")
    
    if not hasattr(model, '__call__'):
        raise TypeError("Model must be callable (have __call__ method)")
    
    if len(X_train) != len(y_train):
        raise ValueError(f"X_train ({len(X_train)} samples) and y_train "
                        f"({len(y_train)} samples) must have same length")
    
    # Determine batch size and number of batches
    n_samples = len(X_train)
    if batch_size is None:
        batch_size = n_samples  # Full batch
    
    # Ensure batch_size is valid
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if batch_size > n_samples:
        batch_size = n_samples
    
    # Calculate number of batches
    n_batches = (n_samples + batch_size - 1) // batch_size  # Ceiling division
    
    # Training header
    if verbose:
        print("\n" + "=" * 80)
        print(" " * 30 + "TRAINING STARTED")
        print("=" * 80)
        print()
        print(f"Model: {model.__class__.__name__}")
        print(f"Parameters: {len(model.parameters())} learnable weights/biases")
        print(f"Training samples: {n_samples}")
        print(f"Batch size: {batch_size}")
        print(f"Batches per epoch: {n_batches}")
        print(f"Training mode: {'Full Batch' if batch_size == n_samples else 'Mini-Batch' if batch_size > 1 else 'SGD (Stochastic)'}")
        print(f"Shuffle: {shuffle}")
        print(f"Loss function: {loss_function.__name__}")
        print(f"Learning rate: {learning_rate}")
        print(f"Epochs: {epochs}")
        print()
        print("Training progress:")
        print("-" * 80)
    
    # Track training history
    loss_history = []
    
    # Training loop
    for epoch in range(epochs):
        # ===================================================================
        # STEP 0: SHUFFLE DATA (if enabled)
        # ===================================================================
        if shuffle:
            # Create indices and shuffle them
            import random
            indices = list(range(n_samples))
            random.shuffle(indices)
            # Reorder X_train and y_train
            X_train_epoch = [X_train[i] for i in indices]
            y_train_epoch = [y_train[i] for i in indices]
        else:
            X_train_epoch = X_train
            y_train_epoch = y_train
        
        # Track loss for this epoch (average across all batches)
        epoch_loss = 0.0
        
        # ===================================================================
        # BATCH PROCESSING
        # ===================================================================
        for batch_idx in range(n_batches):
            # Calculate batch boundaries
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, n_samples)
            
            # Extract batch data
            X_batch = X_train_epoch[start_idx:end_idx]
            y_batch = y_train_epoch[start_idx:end_idx]
            
            # ===============================================================
            # STEP 1: FORWARD PASS - Make predictions for this batch
            # ===============================================================
            predictions = []
            for x in X_batch:
                # Model predicts output for this input
                # This is where Y = MX + C happens (possibly through multiple layers)
                pred = model(x)
                predictions.append(pred)
            
            # ===============================================================
            # STEP 2: CALCULATE LOSS - How wrong are we on this batch?
            # ===============================================================
            loss = loss_function(predictions, y_batch)
            epoch_loss += loss.data
            
            # ===============================================================
            # STEP 3: BACKWARD PASS - Calculate gradients
            # ===============================================================
            # Reset all gradients to zero before backpropagation
            # (Gradients accumulate, so we must reset them each iteration)
            for param in model.parameters():
                param.grad = 0.0
            
            # Backpropagate: Calculate how each parameter affects the loss
            # This computes ∂loss/∂param for every parameter
            loss.backward()
            
            # ===============================================================
            # STEP 4: PARAMETER UPDATE - Improve the model
            # ===============================================================
            # Gradient descent: Move parameters in direction that reduces loss
            # Formula: param_new = param_old - learning_rate × gradient
            for param in model.parameters():
                param.data -= learning_rate * param.grad
        
        # ===================================================================
        # STEP 5: EPOCH STATISTICS
        # ===================================================================
        # Calculate average loss for this epoch
        avg_epoch_loss = epoch_loss / n_batches
        loss_history.append(avg_epoch_loss)
        
        # ===================================================================
        # STEP 6: PROGRESS REPORTING
        # ===================================================================
        if verbose and epoch % print_every == 0:
            print(f"Epoch {epoch:4d}/{epochs}: Avg Loss = {avg_epoch_loss:.6f}")
        
        # ===================================================================
        # STEP 7: UPDATE VISUALIZER (if enabled)
        # ===================================================================
        if visualizer is not None:
            visualizer.update(epoch, avg_epoch_loss, model)
    
    # Training complete
    if verbose:
        print("-" * 80)
        print()
        print("✅ TRAINING COMPLETED!")
        print()
        print(f"Initial loss: {loss_history[0]:.6f}")
        print(f"Final loss:   {loss_history[-1]:.6f}")
        print(f"Improvement:  {loss_history[0] - loss_history[-1]:.6f} "
              f"({100 * (1 - loss_history[-1] / loss_history[0]):.1f}% reduction)")
        print(f"Total weight updates: {epochs * n_batches}")
        print()
        print("=" * 80 + "\n")
    
    # Return training history
    return {
        'loss_history': loss_history,
        'final_loss': loss_history[-1],
        'epochs_trained': epochs,
        'batches_per_epoch': n_batches
    }


def train_linear_model(X_data, y_data, learning_rate=0.1, epochs=50, verbose=True):
    """
    Train a simple linear model: Y = M*X + C
    
    This is a simplified training function for linear regression,
    demonstrating the fundamental Y = MX + C equation.
    
    Args:
        X_data (list): Input data points (list of floats)
                      Example: [0.0, 1.0, 2.0, 3.0, 4.0]
        
        y_data (list): Target values (list of floats)
                      Example: [1.0, 3.0, 5.0, 7.0, 9.0]
        
        learning_rate (float): Step size for gradient descent
                              Default: 0.1
        
        epochs (int): Number of training iterations
                     Default: 50
        
        verbose (bool): Whether to print training progress
                       Default: True
    
    Returns:
        dict: Contains:
            - 'M': Learned slope (Value object)
            - 'C': Learned intercept (Value object)
            - 'loss_history': List of loss values per epoch
            - 'final_loss': Final loss value
    
    Example:
        >>> # Generate linear data: Y = 2*X + 1
        >>> X_data = [0.0, 1.0, 2.0, 3.0, 4.0]
        >>> y_data = [1.0, 3.0, 5.0, 7.0, 9.0]
        >>> 
        >>> # Train
        >>> result = train_linear_model(X_data, y_data)
        >>> 
        >>> # Check learned parameters
        >>> print(f"Learned equation: Y = {result['M'].data:.2f}*X + {result['C'].data:.2f}")
    
    Mathematical Process:
        Initialize: M = random, C = random
        For each epoch:
            1. Predict: Y' = M*X + C for all X
            2. Loss: L = (1/n) × Σ(Y' - Y)²
            3. Gradients: ∂L/∂M and ∂L/∂C
            4. Update: M -= lr × ∂L/∂M, C -= lr × ∂L/∂C
    """
    
    import random
    
    if len(X_data) != len(y_data):
        raise ValueError("X_data and y_data must have same length")
    
    # Initialize parameters (random guess)
    M = Value(random.uniform(-1, 1), label="M (slope)")
    C = Value(random.uniform(-1, 1), label="C (intercept)")
    
    if verbose:
        print("\n" + "=" * 80)
        print(" " * 25 + "LINEAR REGRESSION: Y = MX + C")
        print("=" * 80)
        print()
        print(f"Training data: {len(X_data)} samples")
        print(f"Initial guess: Y = {M.data:.4f}*X + {C.data:.4f}")
        print()
        print("Training...")
        print("-" * 80)
    
    loss_history = []
    
    for epoch in range(epochs):
        # Forward pass: Make predictions
        predictions = []
        for x in X_data:
            x_val = Value(x)
            y_pred = M * x_val + C  # Y = MX + C (the fundamental equation!)
            predictions.append(y_pred)
        
        # Calculate loss
        targets = [Value(y) for y in y_data]
        loss = mean_squared_error(predictions, targets)
        loss_history.append(loss.data)
        
        # Backward pass: Calculate gradients
        M.grad = 0
        C.grad = 0
        loss.backward()
        
        # Update parameters
        M.data -= learning_rate * M.grad
        C.data -= learning_rate * C.grad
        
        # Progress report
        if verbose:
            print(f"Epoch {epoch:4d}: Loss = {loss.data:.6f}, "
                  f"M = {M.data:.4f}, C = {C.data:.4f}")
    
    if verbose:
        print("-" * 80)
        print()
        print(f"✅ Final equation: Y = {M.data:.4f}*X + {C.data:.4f}")
        print(f"   Final loss: {loss_history[-1]:.6f}")
        print()
        print("=" * 80 + "\n")
    
    return {
        'M': M,
        'C': C,
        'loss_history': loss_history,
        'final_loss': loss_history[-1]
    }
