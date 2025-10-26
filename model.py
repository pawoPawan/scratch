"""
Model utilities for saving, loading, and making predictions.
Also handles saving/loading normalization parameters.

Includes NormalizedModel wrapper for production-ready interface.
"""

import json
import pickle
import numpy as np
from value import Value
from mlp import MLP


class NormalizedModel:
    """
    Production-ready model wrapper with integrated normalization.
    
    This class wraps an MLP model and normalizer, providing a simple interface
    that accepts raw inputs and returns raw predictions. All normalization is
    handled internally.
    
    **PRODUCTION BEST PRACTICE**: Use this class for deployment!
    
    Usage:
        # Training
        model = MLP(nin=10, nouts=[32, 16, 1])
        # ... train model on normalized data ...
        integrated_model = NormalizedModel(model, normalizer)
        
        # Prediction (single sample)
        raw_features = [0, 0, 1, 3, 1, 2000, 1, 0, 77.5, 12.9]
        price = integrated_model.predict(raw_features)
        
        # Prediction (batch)
        predictions = integrated_model.predict_batch([raw_features1, raw_features2, ...])
        
        # Save/Load
        integrated_model.save('model.json')
        loaded_model = NormalizedModel.load('model.json')
    """
    
    def __init__(self, model, normalizer):
        """
        Initialize integrated model.
        
        Args:
            model: Trained MLP model (expects normalized inputs)
            normalizer: DataNormalizer fitted on training data
        """
        self.model = model
        self.normalizer = normalizer
        
        if normalizer is None:
            raise ValueError("Normalizer cannot be None! Model requires normalization.")
    
    def predict(self, raw_features):
        """
        Make prediction on RAW (unnormalized) features.
        
        This is the main production interface - user provides raw features,
        gets back raw prediction. All normalization handled internally!
        
        Args:
            raw_features: List or array of raw feature values
                         e.g., [0, 0, 1, 3, 1, 2000, 1, 0, 77.5, 12.9]
        
        Returns:
            float: Raw prediction (e.g., house price in lakhs)
        """
        # 1. Normalize input internally
        normalized_features = self.normalizer.normalize_features(raw_features)
        
        # 2. Convert to Value objects for model
        input_values = [Value(f) for f in normalized_features]
        
        # 3. Get normalized prediction from model
        normalized_prediction = self.model(input_values)
        
        # Extract data from Value object
        if hasattr(normalized_prediction, 'data'):
            normalized_prediction = normalized_prediction.data
        
        # 4. Denormalize output internally
        raw_prediction = self.normalizer.denormalize_target(normalized_prediction)
        
        return raw_prediction
    
    def predict_batch(self, raw_features_list):
        """
        Make predictions on multiple samples.
        
        Args:
            raw_features_list: List of raw feature lists
                              [[features1], [features2], ...]
        
        Returns:
            list: List of raw predictions
        """
        return [self.predict(features) for features in raw_features_list]
    
    def save(self, filename='normalized_model.json'):
        """
        Save integrated model (neural network + normalizer) to single file.
        
        Args:
            filename: Output filename
        """
        save_model(
            self.model,
            filename=filename,
            input_size=len(self.normalizer.feature_means),
            activation='tanh',  # Assuming tanh, could be made configurable
            normalizer=self.normalizer
        )
        print(f"✅ Integrated model saved! Use NormalizedModel.load('{filename}') to load.")
    
    @classmethod
    def load(cls, filename='normalized_model.json'):
        """
        Load integrated model from file.
        
        Args:
            filename: Input filename
        
        Returns:
            NormalizedModel: Loaded integrated model ready for predictions
        """
        model, normalizer = load_model(filename, return_normalizer=True)
        
        if normalizer is None:
            raise ValueError(
                f"No normalization data found in {filename}! "
                "Cannot create NormalizedModel without normalizer."
            )
        
        print("✅ Integrated model loaded! Ready for predictions with raw inputs.")
        return cls(model, normalizer)
    
    def __call__(self, raw_features):
        """Allow model(features) syntax."""
        return self.predict(raw_features)
    
    def __repr__(self):
        """String representation."""
        nin = len(self.normalizer.feature_means)
        nouts = [len(layer.neurons) for layer in self.model.layers]
        return f"NormalizedModel({nin} → {' → '.join(map(str, nouts))})"


def save_model(model, filename='trained_model.json', input_size=2, activation='tanh', normalizer=None):
    """
    Save a trained model to JSON file, optionally with normalization parameters.
    
    **BEST PRACTICE**: Always save normalizer with model for production use!
    
    Args:
        model: The trained MLP model
        filename: Output filename (default: 'trained_model.json')
        input_size: Number of input features
        activation: Activation function used
        normalizer: DataNormalizer object (optional, but RECOMMENDED!)
                   If provided, normalization parameters are saved in the same file
    
    Returns:
        dict: Model data that was saved
    """
    # Extract layer sizes from model
    layer_sizes = []
    for layer in model.layers:
        layer_sizes.append(len(layer.neurons))
    
    # Extract model parameters
    model_data = {
        'architecture': {
            'input_size': input_size,
            'layer_sizes': layer_sizes,
            'activation': activation
        },
        'parameters': [p.data for p in model.parameters()]
    }
    
    # 🔑 NEW: Include normalization parameters if provided
    if normalizer is not None:
        model_data['normalization'] = {
            'enabled': True,
            'feature_means': normalizer.feature_means.tolist(),
            'feature_stds': normalizer.feature_stds.tolist(),
            'target_mean': float(normalizer.target_mean),
            'target_std': float(normalizer.target_std)
        }
    else:
        model_data['normalization'] = {
            'enabled': False
        }
    
    with open(filename, 'w') as f:
        json.dump(model_data, f, indent=2)
    
    print(f"✓ Model saved to {filename}")
    print(f"  Architecture: {input_size} → {' → '.join(map(str, layer_sizes))}")
    print(f"  Activation: {activation}")
    print(f"  Parameters: {len(model_data['parameters'])}")
    
    if normalizer is not None:
        print(f"  ✅ Normalization: INCLUDED (feature_means, feature_stds, target_mean, target_std)")
        print(f"     Feature means: {[f'{m:.2f}' for m in normalizer.feature_means[:5]]} ...")
        print(f"     Target mean: {normalizer.target_mean:.2f}, std: {normalizer.target_std:.2f}")
    else:
        print(f"  ⚠️  Normalization: NOT INCLUDED (add normalizer=... to save it)")
    
    print()
    return model_data


def load_model(filename='trained_model.json', return_normalizer=True):
    """
    Load a saved model from JSON file, optionally with normalization parameters.
    
    Args:
        filename: Input filename (default: 'trained_model.json')
        return_normalizer: If True, returns (model, normalizer) tuple
                          If False, returns model only (backward compatible)
    
    Returns:
        If return_normalizer=True:  (model, normalizer) tuple
        If return_normalizer=False: model only
        
        Where normalizer is:
        - DataNormalizer object if normalization was saved
        - None if no normalization was saved
    """
    with open(filename, 'r') as f:
        model_data = json.load(f)
    
    # Reconstruct the model with saved architecture
    model = MLP(
        nin=model_data['architecture']['input_size'],
        nouts=model_data['architecture']['layer_sizes'],
        activation=model_data['architecture']['activation']
    )
    
    # Restore saved parameters
    for param, saved_value in zip(model.parameters(), model_data['parameters']):
        param.data = saved_value
    
    print(f"✓ Model loaded from {filename}")
    print(f"  Architecture: {model_data['architecture']['input_size']} → "
          f"{' → '.join(map(str, model_data['architecture']['layer_sizes']))}")
    print(f"  Activation: {model_data['architecture']['activation']}")
    print(f"  Parameters: {len(model_data['parameters'])}")
    
    # 🔑 NEW: Load normalization parameters if present
    normalizer = None
    if 'normalization' in model_data and model_data['normalization'].get('enabled', False):
        # Import here to avoid circular dependency
        from data_house import DataNormalizer
        
        normalizer = DataNormalizer()
        normalizer.feature_means = np.array(model_data['normalization']['feature_means'])
        normalizer.feature_stds = np.array(model_data['normalization']['feature_stds'])
        normalizer.target_mean = model_data['normalization']['target_mean']
        normalizer.target_std = model_data['normalization']['target_std']
        normalizer.fitted = True
        
        print(f"  ✅ Normalization: LOADED")
        print(f"     Feature means: {[f'{m:.2f}' for m in normalizer.feature_means[:5]]} ...")
        print(f"     Target mean: {normalizer.target_mean:.2f}, std: {normalizer.target_std:.2f}")
    else:
        print(f"  ⚠️  Normalization: NOT FOUND in file")
    
    print()
    
    if return_normalizer:
        return model, normalizer
    else:
        return model


def save_normalizer(normalizer, filename='normalizer.pkl'):
    """
    Save normalization parameters to a pickle file.
    
    This is CRITICAL for production! You must save normalization parameters
    computed during training to normalize new data correctly.
    
    Args:
        normalizer: DataNormalizer object with fitted statistics
        filename: Output filename (default: 'normalizer.pkl')
    
    Returns:
        None
    """
    if normalizer is None:
        print("⚠️  Warning: normalizer is None, not saving.")
        return
    
    with open(filename, 'wb') as f:
        pickle.dump(normalizer, f)
    
    print(f"✓ Normalizer saved to {filename}")
    print(f"  Feature means: {[f'{m:.2f}' for m in normalizer.feature_means[:5]]} ...")
    print(f"  Feature stds:  {[f'{s:.2f}' for s in normalizer.feature_stds[:5]]} ...")
    print(f"  Target mean:   {normalizer.target_mean:.2f}")
    print(f"  Target std:    {normalizer.target_std:.2f}")
    print(f"  ⚠️  IMPORTANT: Keep this file! Model won't work without it!\n")


def load_normalizer(filename='normalizer.pkl'):
    """
    Load normalization parameters from a pickle file.
    
    Args:
        filename: Input filename (default: 'normalizer.pkl')
    
    Returns:
        DataNormalizer: Loaded normalizer with training statistics
    """
    with open(filename, 'rb') as f:
        normalizer = pickle.load(f)
    
    print(f"✓ Normalizer loaded from {filename}")
    print(f"  Feature means: {[f'{m:.2f}' for m in normalizer.feature_means[:5]]} ...")
    print(f"  Feature stds:  {[f'{s:.2f}' for s in normalizer.feature_stds[:5]]} ...")
    print(f"  Target mean:   {normalizer.target_mean:.2f}")
    print(f"  Target std:    {normalizer.target_std:.2f}\n")
    
    return normalizer


def predict(model, x1, x2):
    """
    Make a prediction for a single input.
    
    Args:
        model: The trained MLP model
        x1: First input feature
        x2: Second input feature
    
    Returns:
        float: Model prediction (raw output)
    """
    input_data = [Value(x1), Value(x2)]
    output = model(input_data)
    return output.data


def predict_batch(model, X_list):
    """
    Make predictions for a batch of inputs.
    
    Args:
        model: The trained MLP model
        X_list: List of input tuples [(x1, x2), ...]
    
    Returns:
        list: List of predictions
    """
    predictions = []
    for x1, x2 in X_list:
        pred = predict(model, x1, x2)
        predictions.append(pred)
    return predictions


def evaluate_model(model, X_data, y_data, num_samples=10, threshold=0.5):
    """
    Evaluate model on dataset and print results.
    
    Args:
        model: The trained MLP model
        X_data: List of input data [Value objects]
        y_data: List of target data [Value objects]
        num_samples: Number of samples to display (default: 10)
        threshold: Classification threshold (default: 0.5)
    
    Returns:
        dict: Evaluation results with accuracy metrics
    """
    print("Making predictions on test samples:")
    print("-" * 80)
    print(f"{'Input X1':<15} {'Input X2':<15} {'Prediction':<15} {'Actual':<15} {'Match':<10}")
    print("-" * 80)
    
    # Test on first N samples
    correct = 0
    for i in range(min(num_samples, len(X_data))):
        pred = model(X_data[i])
        pred_class = 1 if pred.data > threshold else 0
        actual_class = int(y_data[i].data)
        match = "✓" if pred_class == actual_class else "✗"
        if pred_class == actual_class:
            correct += 1
        
        print(f"{X_data[i][0].data:<15.4f} {X_data[i][1].data:<15.4f} {pred.data:<15.4f} {y_data[i].data:<15.1f} {match:<10}")
    
    sample_accuracy = (correct / min(num_samples, len(X_data))) * 100
    print("-" * 80)
    print(f"Accuracy on test samples: {correct}/{min(num_samples, len(X_data))} ({sample_accuracy:.1f}%)\n")
    
    # Calculate accuracy on full dataset
    print("=" * 80)
    print("  FULL DATASET EVALUATION")
    print("=" * 80 + "\n")
    
    correct_full = 0
    for i in range(len(X_data)):
        pred = model(X_data[i])
        pred_class = 1 if pred.data > threshold else 0
        actual_class = int(y_data[i].data)
        if pred_class == actual_class:
            correct_full += 1
    
    accuracy_full = (correct_full / len(X_data)) * 100
    print(f"Total samples: {len(X_data)}")
    print(f"Correct predictions: {correct_full}")
    print(f"Accuracy: {accuracy_full:.2f}%\n")
    
    return {
        'sample_accuracy': sample_accuracy,
        'full_accuracy': accuracy_full,
        'total_correct': correct_full,
        'total_samples': len(X_data)
    }


def main():
    """Demonstration of loading and using a saved model."""
    print("=" * 80)
    print("  LOAD SAVED MODEL AND MAKE PREDICTIONS")
    print("=" * 80 + "\n")
    
    # Load the saved model
    model = load_model('trained_model.json')
    
    # Make predictions on custom inputs
    print("=" * 80)
    print("  CUSTOM PREDICTIONS")
    print("=" * 80 + "\n")
    
    test_inputs = [
        (-1.0, 0.0),   # Should be class 0
        (0.0, 0.0),    # Boundary region
        (1.0, 0.5),    # Should be class 1
        (1.5, -0.2),   # Should be class 1
        (-0.5, 0.8),   # Should be class 0
        (0.5, 0.2),    # Boundary region
    ]
    
    print(f"{'X1':<10} {'X2':<10} {'Raw Output':<15} {'Predicted Class':<18}")
    print("-" * 53)
    
    for x1, x2 in test_inputs:
        raw_output = predict(model, x1, x2)
        pred_class = 1 if raw_output > 0.5 else 0
        print(f"{x1:<10.2f} {x2:<10.2f} {raw_output:<15.4f} {pred_class:<18}")
    
    print("\n" + "=" * 80)
    print("  BATCH PREDICTION")
    print("=" * 80 + "\n")
    
    # Batch prediction
    batch_inputs = [(-1.0, 0.1), (1.0, 0.5), (0.5, 0.3)]
    predictions = predict_batch(model, batch_inputs)
    
    print(f"Batch inputs: {batch_inputs}")
    print(f"Predictions: {[f'{p:.4f}' for p in predictions]}")
    print(f"Classes: {[1 if p > 0.5 else 0 for p in predictions]}\n")


if __name__ == "__main__":
    main()

