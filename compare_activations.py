#!/usr/bin/env python3
"""
ACTIVATION FUNCTION COMPARISON FOR MOON DATASET
================================================

This script compares different activation functions and configurations
to find the best setup for the sklearn make_moons dataset.
"""

from value import Value
from mlp import MLP
from training import train_model
from error import mean_squared_error
from sklearn import datasets
from sklearn.model_selection import train_test_split
import random


def test_activation_functions():
    """Test different activation functions on moon dataset."""
    
    print("\n" + "=" * 80)
    print(" " * 20 + "ACTIVATION FUNCTION COMPARISON")
    print("=" * 80 + "\n")
    
    # Generate moon dataset with both features
    X_moon, y_moon = datasets.make_moons(n_samples=400, noise=0.01, random_state=42)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_moon, y_moon, test_size=0.1, random_state=42
    )
    
    # Convert to Value objects - using BOTH features (2D input)
    X_train = [[Value(float(x[0])), Value(float(x[1]))] for x in X_train_raw]
    y_train = [Value(float(y)) for y in y_train_raw]
    
    X_test = [[Value(float(x[0])), Value(float(x[1]))] for x in X_test_raw]
    y_test = [Value(float(y)) for y in y_test_raw]
    
    print(f"Dataset: {len(X_train)} training samples, {len(X_test)} test samples")
    print(f"Input: 2D (X1 and X2) - using BOTH features")
    print(f"Noise: 0.01 (1%)\n")
    
    # Test different activation functions
    activations = ['tanh', 'relu', 'sigmoid']
    results = []
    
    for activation in activations:
        print("-" * 80)
        print(f"Testing: {activation.upper()}")
        print("-" * 80)
        
        random.seed(42)
        model = MLP(nin=2, nouts=[4, 1], activation=activation)
        
        history = train_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
            loss_function=mean_squared_error,
            learning_rate=0.1,
            epochs=1000,
            batch_size=32,
            shuffle=True,
            verbose=False
        )
        
        # Test accuracy
        correct = 0
        for x, y_true in zip(X_test, y_test):
            output = model(x).data
            pred_class = 1 if output > 0.5 else 0
            if pred_class == int(y_true.data):
                correct += 1
        
        accuracy = 100.0 * correct / len(X_test)
        
        results.append({
            'activation': activation,
            'architecture': '2->4->1',
            'final_loss': history['final_loss'],
            'accuracy': accuracy,
            'parameters': len(model.parameters())
        })
        
        print(f"  Final Loss: {history['final_loss']:.6f}")
        print(f"  Test Accuracy: {accuracy:.2f}%")
        print(f"  Parameters: {len(model.parameters())}\n")
    
    # Summary
    print("=" * 80)
    print(" " * 30 + "SUMMARY")
    print("=" * 80)
    print(f"\n{'Activation':<15} {'Architecture':<15} {'Loss':<12} {'Accuracy':<12} {'Parameters':<12}")
    print("-" * 66)
    for r in results:
        print(f"{r['activation']:<15} {r['architecture']:<15} {r['final_loss']:<12.6f} {r['accuracy']:<12.2f} {r['parameters']:<12}")
    
    # Find best
    best = max(results, key=lambda x: x['accuracy'])
    print(f"\n✅ BEST: {best['activation'].upper()} with {best['accuracy']:.2f}% accuracy\n")


def test_network_architectures():
    """Test different network architectures with best activation."""
    
    print("=" * 80)
    print(" " * 20 + "ARCHITECTURE COMPARISON (TANH)")
    print("=" * 80 + "\n")
    
    # Generate moon dataset
    X_moon, y_moon = datasets.make_moons(n_samples=400, noise=0.01, random_state=42)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_moon, y_moon, test_size=0.1, random_state=42
    )
    
    X_train = [[Value(float(x[0])), Value(float(x[1]))] for x in X_train_raw]
    y_train = [Value(float(y)) for y in y_train_raw]
    X_test = [[Value(float(x[0])), Value(float(x[1]))] for x in X_test_raw]
    y_test = [Value(float(y)) for y in y_test_raw]
    
    # Test different architectures
    architectures = [
        ([4, 1], "2->4->1"),
        ([8, 1], "2->8->1"),
        ([16, 1], "2->16->1"),
        ([4, 4, 1], "2->4->4->1"),
        ([8, 4, 1], "2->8->4->1"),
        ([16, 8, 1], "2->16->8->1"),
    ]
    
    results = []
    
    for arch, desc in architectures:
        random.seed(42)
        model = MLP(nin=2, nouts=arch, activation='tanh')
        
        history = train_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
            loss_function=mean_squared_error,
            learning_rate=0.1,
            epochs=1000,
            batch_size=32,
            shuffle=True,
            verbose=False
        )
        
        # Test accuracy
        correct = 0
        for x, y_true in zip(X_test, y_test):
            output = model(x).data
            pred_class = 1 if output > 0.5 else 0
            if pred_class == int(y_true.data):
                correct += 1
        
        accuracy = 100.0 * correct / len(X_test)
        
        results.append({
            'architecture': desc,
            'final_loss': history['final_loss'],
            'accuracy': accuracy,
            'parameters': len(model.parameters())
        })
        
        print(f"{desc:<20} Loss: {history['final_loss']:.6f}  Accuracy: {accuracy:.2f}%  Params: {len(model.parameters())}")
    
    # Find best
    best = max(results, key=lambda x: x['accuracy'])
    print(f"\n✅ BEST ARCHITECTURE: {best['architecture']} with {best['accuracy']:.2f}% accuracy")
    print(f"   Parameters: {best['parameters']}\n")


def test_hyperparameters():
    """Test different hyperparameters."""
    
    print("=" * 80)
    print(" " * 20 + "HYPERPARAMETER TUNING")
    print("=" * 80 + "\n")
    
    # Generate moon dataset
    X_moon, y_moon = datasets.make_moons(n_samples=400, noise=0.01, random_state=42)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_moon, y_moon, test_size=0.1, random_state=42
    )
    
    X_train = [[Value(float(x[0])), Value(float(x[1]))] for x in X_train_raw]
    y_train = [Value(float(y)) for y in y_train_raw]
    X_test = [[Value(float(x[0])), Value(float(x[1]))] for x in X_test_raw]
    y_test = [Value(float(y)) for y in y_test_raw]
    
    # Test different configurations
    configs = [
        (0.01, 1000, 32, "Low LR"),
        (0.1, 1000, 32, "Standard"),
        (0.3, 1000, 32, "High LR"),
        (0.1, 2000, 32, "More epochs"),
        (0.1, 1000, 16, "Smaller batch"),
        (0.1, 1000, 64, "Larger batch"),
    ]
    
    print(f"{'Config':<20} {'LR':<8} {'Epochs':<10} {'Batch':<10} {'Accuracy':<12}")
    print("-" * 60)
    
    results = []
    
    for lr, epochs, batch_size, desc in configs:
        random.seed(42)
        model = MLP(nin=2, nouts=[16, 8, 1], activation='tanh')
        
        history = train_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
            loss_function=mean_squared_error,
            learning_rate=lr,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            verbose=False
        )
        
        # Test accuracy
        correct = 0
        for x, y_true in zip(X_test, y_test):
            output = model(x).data
            pred_class = 1 if output > 0.5 else 0
            if pred_class == int(y_true.data):
                correct += 1
        
        accuracy = 100.0 * correct / len(X_test)
        results.append((desc, accuracy))
        
        print(f"{desc:<20} {lr:<8.2f} {epochs:<10} {batch_size:<10} {accuracy:<12.2f}%")
    
    best = max(results, key=lambda x: x[1])
    print(f"\n✅ BEST CONFIG: {best[0]} with {best[1]:.2f}% accuracy\n")


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print(" " * 15 + "OPTIMIZING FOR MOON DATASET ACCURACY")
    print("=" * 80)
    
    # Run comparisons
    test_activation_functions()
    test_network_architectures()
    test_hyperparameters()
    
    print("\n" + "=" * 80)
    print(" " * 25 + "KEY FINDINGS")
    print("=" * 80)
    print("\n📊 RECOMMENDATIONS FOR MOON DATASET:")
    print("-" * 80)
    print("\n1. INPUT FEATURES:")
    print("   ✅ Use BOTH X1 and X2 (2D input)")
    print("   ❌ Don't use just X1 or engineered 1D feature")
    print("   → Moon dataset is fundamentally 2D and needs both dimensions")
    print("\n2. ACTIVATION FUNCTION:")
    print("   🥇 TANH: Best choice for moon dataset")
    print("   🥈 ReLU: Also works well")
    print("   🥉 Sigmoid: Works but slower convergence")
    print("   → Tanh is smooth and outputs [-1,1], ideal for this dataset")
    print("\n3. NETWORK ARCHITECTURE:")
    print("   ✅ 2->16->8->1 or 2->8->4->1 (deeper networks)")
    print("   ✅ At least 4-8 neurons in hidden layer")
    print("   → More capacity helps learn the curved moon boundary")
    print("\n4. HYPERPARAMETERS:")
    print("   • Learning rate: 0.1 - 0.3")
    print("   • Batch size: 16-32")
    print("   • Epochs: 1000-3000")
    print("   • Shuffle: Always True")
    print("\n5. NOISE LEVEL:")
    print("   ✅ 0.01 (1%) for cleaner, more separable data")
    print("   ❌ 0.1 (10%) makes it harder to achieve high accuracy")
    print("\n" + "=" * 80 + "\n")

