#!/usr/bin/env python3
"""Training demonstrations split by error/loss function."""

from value import Value
from mlp import MLP
from computationgraph import draw_graph_simple
from training import train_model, train_linear_model
from error import mean_squared_error, mean_absolute_error, huber_loss
from model import save_model, load_model, predict, evaluate_model, NormalizedModel
from visualization import visualize_moon_curves
from data import load_moons_dataset
import random


def print_section(title):
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")



def train_with_loss_function(
    X_train, 
    y_train, 
    loss_function,
    loss_name="Custom",
    learning_rate=0.5, 
    epochs=100, 
    batch_size=None,
    shuffle=True,
    verbose=False,
    architecture=[4, 1],
    activation='tanh',
    nin=2,
    seed=42,
    print_header=True,
    print_results=True,
    print_every=10
):
    """
    Generic training function that accepts any loss function.
    
    Args:
        X_train: Training inputs
        y_train: Training targets
        loss_function: Loss function to use (callable)
        loss_name: Name of the loss function for display
        learning_rate: Learning rate for training
        epochs: Number of training epochs
        batch_size: Number of samples per batch (None = full batch)
        shuffle: Whether to shuffle data at start of each epoch
        verbose: Whether to print detailed training progress
        architecture: Network architecture (default: [4, 1])
        activation: Activation function (default: 'tanh')
        nin: Number of input features (default: 2)
        seed: Random seed for reproducibility
        print_header: Whether to print section header
        print_results: Whether to print results
        print_every: Print progress every N epochs (default: 10)
    
    Returns:
        tuple: (trained_model, training_history)
    """
    if print_header:
        print_section(f"Training with {loss_name}")
    
    random.seed(seed)
    model = MLP(nin=nin, nouts=architecture, activation=activation)
    
    history = train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        loss_function=loss_function,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=shuffle,
        verbose=verbose,
        print_every=print_every
    )
    
    if print_results:
        print(f"Final loss ({loss_name}): {history['final_loss']:.6f}")
        print(f"Improvement: {100 * (1 - history['final_loss'] / history['loss_history'][0]):.1f}%\n")
        if batch_size:
            print(f"Batches per epoch: {history['batches_per_epoch']}")
            print(f"Total weight updates: {history['epochs_trained'] * history['batches_per_epoch']}\n")
    
    return model, history


def compare_loss_functions():
    """Compare all three loss functions on the same dataset."""
    print_section("LOSS FUNCTION COMPARISON")
    
    # Generate dataset
    random.seed(42)
    X_train, y_train = [], []
    for i in range(50):
        X_train.extend([[Value(random.uniform(-1, 1)), Value(random.uniform(-1, 1))],
                        [Value(random.uniform(0, 2)), Value(random.uniform(0, 2))]])
        y_train.extend([Value(0.0), Value(1.0)])
    
    print(f"Dataset: {len(X_train)} samples (binary classification)\n")
    
    # Define loss functions to compare
    loss_functions = [
        (mean_squared_error, "MSE (Mean Squared Error)"),
        (mean_absolute_error, "MAE (Mean Absolute Error)"),
        (lambda p, t: huber_loss(p, t, delta=1.0), "Huber Loss (delta=1.0)"),
    ]
    
    # Train with each loss function
    results = {}
    
    for loss_fn, loss_name in loss_functions:
        model, history = train_with_loss_function(
            X_train=X_train,
            y_train=y_train,
            loss_function=loss_fn,
            loss_name=loss_name
        )
        results[loss_name.split()[0]] = history
    
    # Comparison summary
    print_section("Summary: Loss Function Comparison")
    print(f"{'Loss Function':<15} {'Initial Loss':<15} {'Final Loss':<15} {'Improvement':<15}")
    print("-" * 60)
    for name, hist in results.items():
        initial = hist['loss_history'][0]
        final = hist['final_loss']
        improvement = 100 * (1 - final / initial)
        print(f"{name:<15} {initial:<15.4f} {final:<15.4f} {improvement:<15.1f}%")
    print()


def test_architecture_variations():
    """Test different network architectures with MSE."""
    print_section("Architecture Variations (MSE)")
    
    # Generate dataset
    random.seed(42)
    X_train, y_train = [], []
    for i in range(50):
        X_train.extend([[Value(random.uniform(-1, 1)), Value(random.uniform(-1, 1))],
                        [Value(random.uniform(0, 2)), Value(random.uniform(0, 2))]])
        y_train.extend([Value(0.0), Value(1.0)])
    
    architectures = [
        ([3, 1], "2->3->1"),
        ([4, 1], "2->4->1"),
        ([8, 4, 1], "2->8->4->1"),
        ([6, 6, 1], "2->6->6->1"),
    ]
    
    print(f"{'Architecture':<15} {'Parameters':<12} {'Final Loss':<15}")
    print("-" * 42)
    
    for arch, desc in architectures:
        model, history = train_with_loss_function(
            X_train=X_train,
            y_train=y_train,
            loss_function=mean_squared_error,
            loss_name=f"MSE - {desc}",
            learning_rate=0.3,
            epochs=100,
            verbose=False,
            architecture=arch,
            print_header=False,
            print_results=False
        )
        
        print(f"{desc:<15} {len(model.parameters()):<12} {history['final_loss']:<15.6f}")
    print()


def test_hyperparameters():
    """Test different hyperparameter configurations with MSE."""
    print_section("Hyperparameter Tuning (MSE)")
    
    # Generate dataset
    random.seed(42)
    X_train, y_train = [], []
    for i in range(50):
        X_train.extend([[Value(random.uniform(-1, 1)), Value(random.uniform(-1, 1))],
                        [Value(random.uniform(0, 2)), Value(random.uniform(0, 2))]])
        y_train.extend([Value(0.0), Value(1.0)])
    
    configs = [
        (0.1, 50, "Low LR, Few epochs"),
        (0.3, 100, "Standard"),
        (0.5, 150, "Higher LR, More epochs"),
        (0.3, 200, "Standard LR, Many epochs"),
    ]
    
    print(f"{'Config':<30} {'LR':<8} {'Epochs':<8} {'Final Loss':<15}")
    print("-" * 61)
    
    for lr, epochs, desc in configs:
        model, history = train_with_loss_function(
            X_train=X_train,
            y_train=y_train,
            loss_function=mean_squared_error,
            loss_name=desc,
            learning_rate=lr,
            epochs=epochs,
            verbose=False,
            print_header=False,
            print_results=False
        )
        
        print(f"{desc:<30} {lr:<8.2f} {epochs:<8} {history['final_loss']:<15.6f}")
    print()


def test_linear_regression():
    """Test linear regression with MSE."""
    print_section("Linear Regression (Y = MX + C) with MSE")
    
    print("Experiment 1: Perfect data")
    X_perfect = [0.0, 1.0, 2.0, 3.0, 4.0]
    y_perfect = [1.0, 3.0, 5.0, 7.0, 9.0]
    
    result = train_linear_model(
        X_data=X_perfect,
        y_data=y_perfect,
        learning_rate=0.1,
        epochs=50,
        verbose=False
    )
    
    print(f"  True: Y = 2.00*X + 1.00")
    print(f"  Learned: Y = {result['M'].data:.2f}*X + {result['C'].data:.2f}")
    print(f"  M error: {abs(result['M'].data - 2.0):.6f}")
    print(f"  C error: {abs(result['C'].data - 1.0):.6f}\n")
    
    print("Experiment 2: Noisy data")
    random.seed(42)
    X_noisy = [0.0, 1.0, 2.0, 3.0, 4.0]
    y_noisy = [1.0 + random.uniform(-0.3, 0.3),
               3.0 + random.uniform(-0.3, 0.3),
               5.0 + random.uniform(-0.3, 0.3),
               7.0 + random.uniform(-0.3, 0.3),
               9.0 + random.uniform(-0.3, 0.3)]
    
    result = train_linear_model(
        X_data=X_noisy,
        y_data=y_noisy,
        learning_rate=0.1,
        epochs=50,
        verbose=False
    )
    
    print(f"  True: Y = 2.00*X + 1.00")
    print(f"  Learned: Y = {result['M'].data:.2f}*X + {result['C'].data:.2f}")
    print(f"  M error: {abs(result['M'].data - 2.0):.6f}")
    print(f"  C error: {abs(result['C'].data - 1.0):.6f}\n")


def main():
    """
    Main function - trains with sklearn's make_moons dataset.
    
    Note on Normalization:
    ----------------------
    The moon dataset has features already in a reasonable range (roughly -1 to 2),
    so normalization is not critical for this dataset. However, the model saving/loading
    infrastructure supports normalization for datasets that need it (like house prices).
    
    For production use with datasets requiring normalization:
    - Use data_house.py approach (automatic normalization)
    - Create NormalizedModel wrapper for clean API
    - Save with normalizer included in model file
    """
    
    # Load data using our data.py module
    training_data, test_data = load_moons_dataset(
        n_samples=800,
        noise=0.01,
        test_size=0.1,
        random_state=42,
        verbose=False  # We'll print our own summary
    )
    
    print("\n" + "=" * 80)
    print("  TRAINING WITH SKLEARN MAKE_MOONS DATASET")
    print("=" * 80 + "\n")
    
    print(f"Dataset loaded successfully!")
    print(f"  Training samples: {len(training_data)}")
    print(f"  Testing samples:  {len(test_data)}")
    print(f"  Dataset noise: 0.01 (1% noise - cleaner data!)\n")
    
    # Extract features from training_data FOR REGRESSION
    # X_train: List of [Value(x), Value(label)] - x coordinate and which moon
    # y_train: List of Value(y) - y coordinate as output
    print("Feature Extraction for REGRESSION:")
    print("  X_train: extracting [x, label] as input features")
    print("  y_train: extracting y coordinate as output")
    print("  Model learns: Given (x, label) → predict y coordinate for that moon\n")
    
    # Convert to Value objects
    # X_train: list of input lists with 2 features [x, label]
    # y_train: list of Value objects (y coordinates)
    X_train = [[Value(sample['x']), Value(sample['label'])] for sample in training_data]
    y_train = [Value(sample['y']) for sample in training_data]
    
    X_test = [[Value(sample['x']), Value(sample['label'])] for sample in test_data]
    y_test = [Value(sample['y']) for sample in test_data]
    
    # ==========================================================================
    # DATA VALIDATION FOR BATCH TRAINING
    # ==========================================================================
    print("\n" + "=" * 80)
    print("  DATA VALIDATION FOR BATCH TRAINING")
    print("=" * 80 + "\n")
    
    # 1. Validate data structure
    print("✓ Step 1: Validating data structure...")
    assert len(X_train) == len(y_train), f"X_train ({len(X_train)}) and y_train ({len(y_train)}) must have same length!"
    assert len(X_test) == len(y_test), f"X_test ({len(X_test)}) and y_test ({len(y_test)}) must have same length!"
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Test samples: {len(X_test)}")
    print(f"  - All samples paired correctly ✓")
    
    # 2. Validate input features structure
    print("\n✓ Step 2: Validating input features structure...")
    assert all(len(x) == 2 for x in X_train), "Each X_train sample must have 2 features [x, label]"
    assert all(len(x) == 2 for x in X_test), "Each X_test sample must have 2 features [x, label]"
    print(f"  - Each input has 2 features: [x_coordinate, label] ✓")
    
    # 3. Validate Value objects
    print("\n✓ Step 3: Validating Value objects...")
    assert all(isinstance(x[0], Value) and isinstance(x[1], Value) for x in X_train), "X features must be Value objects"
    assert all(isinstance(y, Value) for y in y_train), "y targets must be Value objects"
    print(f"  - All inputs wrapped in Value objects ✓")
    print(f"  - All targets wrapped in Value objects ✓")
    
    # 4. Validate batch configuration
    print("\n✓ Step 4: Validating batch configuration...")
    BATCH_SIZE = 32
    n_samples = len(X_train)
    n_batches = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE  # Ceiling division
    
    print(f"  - Total training samples: {n_samples}")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Batches per epoch: {n_batches}")
    print(f"  - Updates per epoch: {n_batches} (one update per batch)")
    print(f"  - Total updates: {n_batches} batches × 5000 epochs = {n_batches * 5000:,} weight updates")
    
    # 5. Simulate batch splitting to verify
    print("\n✓ Step 5: Simulating batch splitting...")
    batch_samples = []
    for batch_idx in range(n_batches):
        start_idx = batch_idx * BATCH_SIZE
        end_idx = min(start_idx + BATCH_SIZE, n_samples)
        batch_size_actual = end_idx - start_idx
        batch_samples.append(batch_size_actual)
    
    print(f"  - First batch size: {batch_samples[0]} samples")
    print(f"  - Middle batch size: {batch_samples[len(batch_samples)//2]} samples")
    print(f"  - Last batch size: {batch_samples[-1]} samples")
    print(f"  - All batches cover {sum(batch_samples)} samples (expected: {n_samples}) ✓")
    assert sum(batch_samples) == n_samples, "Batches don't cover all samples!"
    
    # 6. Show example batch data
    print("\n✓ Step 6: Example batch data (Batch 0)...")
    X_batch_0 = X_train[0:BATCH_SIZE]
    y_batch_0 = y_train[0:BATCH_SIZE]
    
    print(f"  Batch 0 contains {len(X_batch_0)} input samples:")
    print(f"    First 3 inputs:")
    for i in range(min(3, len(X_batch_0))):
        x_val = X_batch_0[i][0].data
        label_val = int(X_batch_0[i][1].data)
        y_val = y_batch_0[i].data
        print(f"      Sample {i}: x={x_val:.6f}, label={label_val}, target_y={y_val:.6f}")
    
    # 7. Validate label distribution
    print("\n✓ Step 7: Validating label distribution...")
    labels_train = [int(x[1].data) for x in X_train]
    label_0_count = labels_train.count(0)
    label_1_count = labels_train.count(1)
    print(f"  - Training samples with label=0: {label_0_count} ({100*label_0_count/len(labels_train):.1f}%)")
    print(f"  - Training samples with label=1: {label_1_count} ({100*label_1_count/len(labels_train):.1f}%)")
    print(f"  - Balanced distribution ✓")
    
    # 8. Validate data ranges
    print("\n✓ Step 8: Validating data ranges...")
    x_values = [x[0].data for x in X_train]
    y_values = [y.data for y in y_train]
    print(f"  - X range: [{min(x_values):.3f}, {max(x_values):.3f}]")
    print(f"  - Y range: [{min(y_values):.3f}, {max(y_values):.3f}]")
    print(f"  - Labels: [0, 1] (categorical)")
    
    print("\n" + "=" * 80)
    print("  ✓ ALL VALIDATIONS PASSED - DATA READY FOR BATCH TRAINING!")
    print("=" * 80 + "\n")

    # Train model with MSE using batch training
    model, history = train_with_loss_function(
        X_train=X_train,
        y_train=y_train,
        loss_function=mean_squared_error,
        loss_name="MSE",
        learning_rate=0.01,
        epochs=5000,
        batch_size=32,  # Mini-batch training with batch size of 32
        shuffle=True,   # Shuffle data each epoch
        verbose=True,
        print_header=False,
        activation='tanh',
        architecture=[16, 16, 1],  # Hidden layers with 1 output for regression
        nin=2,  # 2 input features: x coordinate and label
        print_results=True,
        print_every=100,
    )
    
    print("\n" + "=" * 80)
    print("  TRAINING COMPLETE")
    print("=" * 80)
    print(f"\nFinal Model: {model}")
    print(f"Final Loss: {history['final_loss']:.6f}")
    print(f"Total Parameters: {len(model.parameters())}")
    print(f"Improvement: {100 * (1 - history['final_loss'] / history['loss_history'][0]):.1f}%\n")
    
    # ==========================================================================
    # POST-TRAINING VERIFICATION
    # ==========================================================================
    print("=" * 80)
    print("  POST-TRAINING VERIFICATION")
    print("=" * 80 + "\n")
    
    print("✓ Verifying batch training was executed correctly...")
    assert 'batches_per_epoch' in history, "Training history missing 'batches_per_epoch'!"
    assert 'epochs_trained' in history, "Training history missing 'epochs_trained'!"
    
    batches_per_epoch = history['batches_per_epoch']
    epochs_trained = history['epochs_trained']
    total_updates = batches_per_epoch * epochs_trained
    
    print(f"  - Epochs trained: {epochs_trained}")
    print(f"  - Batches per epoch: {batches_per_epoch}")
    print(f"  - Total weight updates: {total_updates:,}")
    print(f"  - Expected batches: {n_batches} (calculated earlier)")
    
    assert batches_per_epoch == n_batches, f"Mismatch! Expected {n_batches} batches, got {batches_per_epoch}"
    print(f"\n  ✓ Batch configuration verified: {batches_per_epoch} batches × {epochs_trained} epochs = {total_updates:,} updates")
    
    # Verify training actually improved
    initial_loss = history['loss_history'][0]
    final_loss = history['final_loss']
    improvement_pct = 100 * (1 - final_loss / initial_loss)
    
    print(f"\n✓ Verifying training progress...")
    print(f"  - Initial loss: {initial_loss:.6f}")
    print(f"  - Final loss: {final_loss:.6f}")
    print(f"  - Improvement: {improvement_pct:.1f}%")
    
    if improvement_pct > 50:
        print(f"  ✓ Excellent improvement! Model learned successfully.")
    elif improvement_pct > 20:
        print(f"  ✓ Good improvement! Model learned the pattern.")
    elif improvement_pct > 0:
        print(f"  ⚠ Moderate improvement. Model learned but may need more training.")
    else:
        print(f"  ⚠ Warning: Loss did not improve! Check learning rate or data.")
    
    print("\n" + "=" * 80 + "\n")
    
    # Save the model
    print("=" * 80)
    print("  SAVING MODEL")
    print("=" * 80 + "\n")
    
    model_filename = 'trained_model.json'
    
    # Note: Moon dataset doesn't require normalization (values already in reasonable range)
    # For datasets that need normalization, pass normalizer parameter here
    save_model(
        model, 
        filename=model_filename, 
        input_size=2, 
        activation='tanh',
        normalizer=None  # Moon dataset doesn't use normalization
    )
    
    # Load the model and make predictions
    print("=" * 80)
    print("  LOADING MODEL AND TESTING ON HELD-OUT TEST SET")
    print("=" * 80 + "\n")
    
    # Load model (returns tuple: model, normalizer)
    # For moon dataset, normalizer will be None
    loaded_model, loaded_normalizer = load_model(model_filename, return_normalizer=True)
    
    if loaded_normalizer is not None:
        print("✓ Model loaded with normalization parameters")
    else:
        print("✓ Model loaded (no normalization - data already in good range)")
    
    # ==========================================================================
    # TEST DATA VALIDATION
    # ==========================================================================
    print("✓ Validating test data structure...")
    assert len(X_test) > 0, "No test data available!"
    assert len(X_test) == len(y_test), "X_test and y_test size mismatch!"
    
    # Verify test data structure matches training data
    sample_x = X_test[0]
    sample_y = y_test[0]
    assert len(sample_x) == 2, f"Test input should have 2 features, got {len(sample_x)}"
    assert isinstance(sample_x[0], Value), "Test feature 0 should be Value object"
    assert isinstance(sample_x[1], Value), "Test feature 1 should be Value object"
    assert isinstance(sample_y, Value), "Test target should be Value object"
    
    print(f"  - Test samples: {len(X_test)}")
    print(f"  - Input features per sample: {len(sample_x)} [x, label]")
    print(f"  - Test data structure matches training data ✓\n")
    
    # Test on the held-out test set (REGRESSION)
    print(f"Evaluating on {len(X_test)} test samples:")
    print("-" * 80)
    print(f"{'X (input)':<15} {'Label (input)':<15} {'Y (true)':<15} {'Y (predicted)':<15} {'Error':<15}")
    print("-" * 80)
    
    # Create lists to store results
    test_data_list = []  # List of input test data
    predictions_list = []  # List of predicted y values
    true_output_list = []  # List of true y values
    
    total_error = 0
    for i, (x_input, y_true) in enumerate(zip(X_test, y_test)):
        # Extract input values: [x, label]
        x_val = x_input[0].data
        label_val = int(x_input[1].data)
        
        # Extract true y coordinate
        y_true_val = y_true.data
        
        # Make prediction using x and label
        input_data = [Value(x_val), Value(label_val)]
        output = loaded_model(input_data)
        
        # Extract predicted y
        y_pred = output.data if hasattr(output, 'data') else float(output)
        error = abs(y_pred - y_true_val)
        total_error += error
        
        # Store in lists
        test_data_list.append({
            'x': x_val,
            'label': label_val
        })
        predictions_list.append({
            'y': y_pred,
            'label': label_val
        })
        true_output_list.append({
            'y': y_true_val,
            'label': label_val
        })
        
        print(f"{x_val:<15.6f} {label_val:<15} {y_true_val:<15.6f} {y_pred:<15.6f} {error:<15.6f}")
    
    print("-" * 80)
    mean_error = total_error / len(X_test)
    print(f"\nMean Absolute Error: {mean_error:.6f}")

    # Display summary of the data structures
    print("\n" + "=" * 80)
    print("  DATA STORAGE SUMMARY")
    print("=" * 80)
    print(f"\n1. Test Input Data: {len(test_data_list)} samples")
    print(f"   - Each entry contains: x (coordinate), label (which moon)")
    print(f"   - Example (first sample): {test_data_list[0]}")
    
    print(f"\n2. Predictions List: {len(predictions_list)} samples")
    print(f"   - Each entry contains: y (predicted), label (which moon)")
    print(f"   - Example (first sample): {predictions_list[0]}")
    
    print(f"\n3. True Output List: {len(true_output_list)} samples")
    print(f"   - Each entry contains: y (true), label (which moon)")
    print(f"   - Example (first 5): {true_output_list[:5]}")
    print("\n" + "=" * 80 + "\n")
    
    # Visualize the learned moon curves and decision boundary
    visualize_moon_curves(loaded_model, test_data_list, predictions_list, true_output_list)


if __name__ == "__main__":
    main()
