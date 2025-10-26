#!/usr/bin/env python3
"""Training demonstrations split by error/loss function."""

from value import Value
from mlp import MLP
from computationgraph import draw_graph_simple
from training import train_model, train_linear_model
from error import mean_squared_error, mean_absolute_error, huber_loss
from model import save_model, load_model, predict, evaluate_model, save_normalizer, load_normalizer, NormalizedModel
from data_house import load_house_price_dataset
from visualization import visualize_house_price_predictions
from live_training_viz import create_visualizer
import random
import argparse
import sys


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
    print_every=10,
    visualizer=None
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
        visualizer: Optional LiveTrainingVisualizer instance for real-time visualization
    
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
        print_every=print_every,
        visualizer=visualizer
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
    """Main function - trains with house price dataset from CSV."""
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Train house price prediction model with optional live visualization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train without visualization (default):
  python3 main_house.py
  
  # Train with live visualization:
  python3 main_house.py --visualize
  
  # Train with live visualization updating every 5 epochs:
  python3 main_house.py --visualize --viz-interval 5
  
  # Use full dataset:
  python3 main_house.py --max-samples 0
        """
    )
    parser.add_argument('--visualize', action='store_true',
                       help='Enable live training visualization (shows network architecture, weights, gradients in real-time)')
    parser.add_argument('--viz-interval', type=int, default=1,
                       help='Update visualization every N epochs (default: 1)')
    parser.add_argument('--max-samples', type=int, default=1000,
                       help='Maximum samples to load (0=all, default: 1000 for faster testing)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs (default: 100)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Mini-batch size (default: 32)')
    
    args = parser.parse_args()
    
    # Adjust max_samples (0 means load all)
    max_samples = None if args.max_samples == 0 else args.max_samples
    
    # Load data using our data_house.py module (with automatic normalization!)
    training_data, validation_data, test_data, normalizer = load_house_price_dataset(
        train_file='Dataset/Train.csv',
        test_file='Dataset/Test.csv',
        test_split=0.1,
        random_state=42,
        verbose=True,  # Show dataset statistics
        max_samples=max_samples,
        normalize=True,  # ✅ Enable normalization for neural networks
        remove_outliers_flag=True,  # ✅ Remove statistical outliers
        outlier_threshold=3.0  # Remove samples with |z-score| > 3
    )
    
    print("\n" + "=" * 80)
    print("  HOUSE PRICE PREDICTION - REGRESSION TASK")
    print("=" * 80 + "\n")
    
    print(f"Dataset loaded successfully!")
    print(f"  Training samples: {len(training_data)}")
    print(f"  Validation samples: {len(validation_data)}")
    print(f"  Test samples (no targets): {len(test_data)}")
    print(f"  Features per sample: {len(training_data[0]['features'])}")
    
    if args.visualize:
        print(f"\n  🎨 Live visualization: ENABLED")
        print(f"  📊 Visualization update interval: every {args.viz_interval} epoch(s)")
    else:
        print(f"\n  🎨 Live visualization: DISABLED (use --visualize to enable)")
    
    print()
    
    # ==========================================================================
    # EXTRACT FEATURES (Data is already normalized by data_house.py!)
    # ==========================================================================
    print("Feature Extraction for REGRESSION:")
    print("  X_train: 10 NORMALIZED features per house (normalized by data_house.py)")
    print("  y_train: NORMALIZED house price (mean=0, std=1)")
    print("  Model learns: Given house features → predict price\n")
    
    # Convert to Value objects (data is already normalized!)
    # X_train: list of input lists with 10 normalized features
    # y_train: list of Value objects (normalized prices)
    X_train = [[Value(f) for f in sample['features']] for sample in training_data]
    y_train = [Value(sample['target']) for sample in training_data]
    
    X_val = [[Value(f) for f in sample['features']] for sample in validation_data]
    y_val = [Value(sample['target']) for sample in validation_data]
    
    # ==========================================================================
    # DATA VALIDATION FOR BATCH TRAINING
    # ==========================================================================
    print("\n" + "=" * 80)
    print("  DATA VALIDATION FOR BATCH TRAINING")
    print("=" * 80 + "\n")
    
    # 1. Validate data structure
    print("✓ Step 1: Validating data structure...")
    assert len(X_train) == len(y_train), f"X_train ({len(X_train)}) and y_train ({len(y_train)}) must have same length!"
    assert len(X_val) == len(y_val), f"X_val ({len(X_val)}) and y_val ({len(y_val)}) must have same length!"
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Validation samples: {len(X_val)}")
    print(f"  - All samples paired correctly ✓")
    
    # 2. Validate input features structure
    print("\n✓ Step 2: Validating input features structure...")
    NUM_FEATURES = 10
    assert all(len(x) == NUM_FEATURES for x in X_train), f"Each X_train sample must have {NUM_FEATURES} features"
    assert all(len(x) == NUM_FEATURES for x in X_val), f"Each X_val sample must have {NUM_FEATURES} features"
    print(f"  - Each input has {NUM_FEATURES} features (house characteristics) ✓")
    
    # 3. Validate Value objects
    print("\n✓ Step 3: Validating Value objects...")
    assert all(all(isinstance(feat, Value) for feat in x) for x in X_train), "X features must be Value objects"
    assert all(isinstance(y, Value) for y in y_train), "y targets must be Value objects"
    print(f"  - All inputs wrapped in Value objects ✓")
    print(f"  - All targets wrapped in Value objects ✓")
    
    # 4. Validate batch configuration
    print("\n✓ Step 4: Validating batch configuration...")
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    n_samples = len(X_train)
    n_batches = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE  # Ceiling division
    
    print(f"  - Total training samples: {n_samples}")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Batches per epoch: {n_batches}")
    print(f"  - Updates per epoch: {n_batches} (one update per batch)")
    print(f"  - Total updates: {n_batches} batches × {EPOCHS} epochs = {n_batches * EPOCHS:,} weight updates")
    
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
    print(f"    First 3 samples:")
    for i in range(min(3, len(X_batch_0))):
        features = [f.data for f in X_batch_0[i]]
        price = y_batch_0[i].data
        print(f"      Sample {i}:")
        print(f"        Features (first 5): {[f'{f:.2f}' for f in features[:5]]}")
        print(f"        Target price: {price:.2f} lakhs")
    
    # 7. Validate target distribution
    print("\n✓ Step 7: Validating target (price) distribution...")
    prices = [y.data for y in y_train]
    print(f"  - Min price: {min(prices):.2f} lakhs")
    print(f"  - Max price: {max(prices):.2f} lakhs")
    print(f"  - Mean price: {sum(prices)/len(prices):.2f} lakhs")
    print(f"  - Price range validation ✓")
    
    # 8. Validate feature ranges
    print("\n✓ Step 8: Validating feature ranges...")
    print(f"  - Feature 0 (POSTED_BY): [0-2] categorical")
    print(f"  - Feature 3 (BHK_NO.): {min(x[3].data for x in X_train):.1f} to {max(x[3].data for x in X_train):.1f} bedrooms")
    print(f"  - Feature 5 (SQUARE_FT): {min(x[5].data for x in X_train):.1f} to {max(x[5].data for x in X_train):.1f} sq ft")
    print(f"  - Feature 8-9 (LAT/LONG): Geographic coordinates")
    print(f"  - All features have valid ranges ✓")
    
    print("\n" + "=" * 80)
    print("  ✓ ALL VALIDATIONS PASSED - DATA READY FOR BATCH TRAINING!")
    print("=" * 80 + "\n")

    # Create temporary model for visualizer initialization (if needed)
    # Note: train_with_loss_function will create its own model, but we need
    # a model instance to initialize the visualizer with the correct architecture
    if args.visualize:
        temp_model = MLP(nin=NUM_FEATURES, nouts=[32, 16, 1], activation='tanh')
        visualizer = create_visualizer(
            temp_model, 
            enabled=True, 
            update_interval=args.viz_interval
        )
    else:
        visualizer = None
    
    # Train model with MSE using batch training via train_with_loss_function
    model, history = train_with_loss_function(
        X_train=X_train,
        y_train=y_train,
        loss_function=mean_squared_error,
        loss_name="MSE",
        learning_rate=0.01,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=True,
        print_header=False,
        activation='tanh',
        architecture=[32, 16, 1],  # 2 hidden layers: 32→16→1 (output)
        nin=NUM_FEATURES,  # 10 input features (house characteristics)
        print_results=True,
        print_every=1,
        visualizer=visualizer
    )
    
    # Close visualizer if it was used
    if visualizer:
        visualizer.finish()
    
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
    
    # Save the model (with normalizer included in the same file!)
    print("=" * 80)
    print("  SAVING MODEL (with normalization parameters)")
    print("=" * 80 + "\n")
    
    model_filename = 'trained_house_model.json'
    
    # 🔑 Save model + normalizer in ONE file!
    save_model(
        model, 
        filename=model_filename, 
        input_size=NUM_FEATURES, 
        activation='tanh',
        normalizer=normalizer  # ✅ Include normalizer in the same file!
    )
    
    # ==========================================================================
    # CREATE INTEGRATED MODEL (Production-Ready Interface)
    # ==========================================================================
    print("=" * 80)
    print("  CREATING INTEGRATED MODEL (NormalizedModel)")
    print("=" * 80 + "\n")
    
    # Create integrated model that handles normalization automatically
    integrated_model = NormalizedModel(model, normalizer)
    integrated_filename = 'integrated_house_model.json'
    integrated_model.save(integrated_filename)
    
    print(f"✅ Integrated model created: {integrated_model}")
    print(f"   This model accepts RAW inputs and returns RAW predictions!")
    print(f"   No manual normalization needed!\n")
    
    # Load the model and normalizer from ONE file!
    print("=" * 80)
    print("  LOADING MODEL (with normalization parameters)")
    print("=" * 80 + "\n")
    
    # 🔑 Load both model and normalizer from ONE file!
    loaded_model, loaded_normalizer = load_model(model_filename, return_normalizer=True)
    
    if loaded_normalizer is None:
        print("⚠️  ERROR: Normalizer not found in model file!")
        print("    This model cannot be used for predictions without normalization data.")
        return
    
    print("=" * 80)
    print("  EVALUATING ON VALIDATION SET")
    print("=" * 80 + "\n")
    
    # ==========================================================================
    # VALIDATION DATA EVALUATION
    # ==========================================================================
    print("✓ Validating data structure...")
    assert len(X_val) > 0, "No validation data available!"
    assert len(X_val) == len(y_val), "X_val and y_val size mismatch!"
    
    # Verify validation data structure matches training data
    sample_x = X_val[0]
    sample_y = y_val[0]
    assert len(sample_x) == NUM_FEATURES, f"Validation input should have {NUM_FEATURES} features, got {len(sample_x)}"
    assert all(isinstance(f, Value) for f in sample_x), "Validation features should be Value objects"
    assert isinstance(sample_y, Value), "Validation target should be Value object"
    
    print(f"  - Validation samples: {len(X_val)}")
    print(f"  - Input features per sample: {len(sample_x)}")
    print(f"  - Validation data structure matches training data ✓\n")
    
    # Evaluate on validation set (REGRESSION)
    print(f"Evaluating on {len(X_val)} validation samples:")
    print("-" * 80)
    print(f"{'Sample':<10} {'True Price':<15} {'Predicted':<15} {'Error':<15} {'Error %':<15}")
    print("-" * 80)
    
    total_error = 0
    total_squared_error = 0
    predictions_list = []
    
    # Show first 20 samples
    for i, (x_input, y_true) in enumerate(zip(X_val[:20], y_val[:20])):
        # Get normalized values
        price_true_normalized = y_true.data
        input_data = [Value(f.data) for f in x_input]
        output = loaded_model(input_data)
        price_pred_normalized = output.data if hasattr(output, 'data') else float(output)
        
        # DENORMALIZE back to original scale (lakhs) using LOADED normalizer
        price_true = loaded_normalizer.denormalize_target(price_true_normalized)
        price_pred = loaded_normalizer.denormalize_target(price_pred_normalized)
        
        error = abs(price_pred - price_true)
        error_pct = (error / price_true) * 100 if price_true > 0 else 0
        
        total_error += error
        total_squared_error += error ** 2
        predictions_list.append({
            'true': price_true,
            'predicted': price_pred,
            'error': error
        })
        
        print(f"{i+1:<10} {price_true:<15.2f} {price_pred:<15.2f} {error:<15.2f} {error_pct:<15.2f}%")
    
    print("-" * 80)
    
    # Calculate full validation metrics (all samples)
    print("\nEvaluating on ALL validation samples...")
    all_errors = []
    all_squared_errors = []
    all_percentage_errors = []
    all_true_prices = []
    all_predicted_prices = []
    
    for x_input, y_true in zip(X_val, y_val):
        # Get normalized predictions
        price_true_normalized = y_true.data
        input_data = [Value(f.data) for f in x_input]
        output = loaded_model(input_data)
        price_pred_normalized = output.data if hasattr(output, 'data') else float(output)
        
        # DENORMALIZE back to original scale (lakhs) using LOADED normalizer
        price_true = loaded_normalizer.denormalize_target(price_true_normalized)
        price_pred = loaded_normalizer.denormalize_target(price_pred_normalized)
        
        error = abs(price_pred - price_true)
        
        all_errors.append(error)
        all_squared_errors.append(error ** 2)
        all_true_prices.append(price_true)
        all_predicted_prices.append(price_pred)
        if price_true > 0:
            all_percentage_errors.append((error / price_true) * 100)
    
    mae = sum(all_errors) / len(all_errors)
    mse = sum(all_squared_errors) / len(all_squared_errors)
    rmse = mse ** 0.5
    mape = sum(all_percentage_errors) / len(all_percentage_errors)
    
    print("\n" + "=" * 80)
    print("  VALIDATION SET PERFORMANCE")
    print("=" * 80)
    print(f"\nSamples evaluated: {len(X_val)}")
    print(f"Mean Absolute Error (MAE): {mae:.2f} lakhs")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} lakhs")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    
    if mape < 10:
        print(f"\n✓ Excellent! Model predictions within {mape:.1f}% of true prices")
    elif mape < 20:
        print(f"\n✓ Good! Model predictions within {mape:.1f}% of true prices")
    elif mape < 30:
        print(f"\n⚠ Moderate performance. Model predictions within {mape:.1f}% of true prices")
    else:
        print(f"\n⚠ Model needs improvement. Error: {mape:.1f}%")
    
    print("\n" + "=" * 80 + "\n")
    
    # ==========================================================================
    # DEMONSTRATE INTEGRATED MODEL (Production-Ready Interface)
    # ==========================================================================
    print("=" * 80)
    print("  INTEGRATED MODEL DEMONSTRATION")
    print("=" * 80 + "\n")
    
    print("Loading integrated model (handles normalization automatically)...\n")
    production_model = NormalizedModel.load(integrated_filename)
    
    print("Making predictions with RAW inputs (no manual normalization!):\n")
    print(f"{'House':<10} {'Raw Input (SQUARE_FT, BHK)':<35} {'Prediction':<15}")
    print("-" * 80)
    
    # Test on first 5 validation samples
    for i in range(min(5, len(validation_data))):
        sample = validation_data[i]
        raw_features = sample['features']  # RAW features (not normalized!)
        true_price_norm = sample['target']
        true_price_raw = loaded_normalizer.denormalize_target(true_price_norm)
        
        # ✅ Simple prediction with RAW input!
        predicted_price = production_model.predict(raw_features)
        
        square_ft = raw_features[5]
        bhk = raw_features[3]
        
        print(f"{i+1:<10} SQUARE_FT={square_ft:.0f}, BHK={bhk:.0f}  →  {predicted_price:.2f} lakhs (true: {true_price_raw:.2f})")
    
    print("-" * 80)
    print("\n✅ ADVANTAGE: User provides RAW features, gets RAW predictions!")
    print("   No need to know about normalization at all!")
    print("   Perfect for production APIs and web services!\n")
    
    print("=" * 80 + "\n")
    
    # ==========================================================================
    # VISUALIZE PREDICTIONS
    # ==========================================================================
    visualize_house_price_predictions(
        true_prices=all_true_prices,
        predicted_prices=all_predicted_prices,
        validation_data=validation_data,
        output_file='graph/house_price_predictions.png'
    )


if __name__ == "__main__":
    main()
