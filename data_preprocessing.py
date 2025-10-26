"""
Data Preprocessing Module
==========================

Handles feature scaling and normalization for better training.

WHY NORMALIZATION MATTERS:
- Features on different scales (BHK: 1-5, SQUARE_FT: 500-5000)
- Gradient descent converges MUCH faster with normalized features
- Prevents features with large values from dominating learning
"""

import numpy as np


class DataNormalizer:
    """
    Normalizes features and targets using standardization (z-score).
    
    Formula: normalized = (value - mean) / std
    
    This transforms data to have:
    - Mean = 0
    - Standard deviation = 1
    """
    
    def __init__(self):
        """Initialize normalizer (statistics will be computed on fit)"""
        self.feature_means = None
        self.feature_stds = None
        self.target_mean = None
        self.target_std = None
        self.fitted = False
    
    def fit(self, training_data):
        """
        Compute normalization statistics from training data.
        
        Args:
            training_data: List of dicts with 'features' and 'target'
        """
        # Extract features and targets
        features = np.array([s['features'] for s in training_data])
        targets = np.array([s['target'] for s in training_data])
        
        # Compute statistics
        self.feature_means = features.mean(axis=0)
        self.feature_stds = features.std(axis=0)
        
        # Handle constant features (std = 0)
        self.feature_stds[self.feature_stds == 0] = 1.0
        
        self.target_mean = targets.mean()
        self.target_std = targets.std()
        
        if self.target_std == 0:
            self.target_std = 1.0
        
        self.fitted = True
        
        print("\n" + "=" * 80)
        print("  DATA NORMALIZATION STATISTICS")
        print("=" * 80 + "\n")
        print("Feature means:", [f"{m:.2f}" for m in self.feature_means[:5]], "...")
        print("Feature stds: ", [f"{s:.2f}" for s in self.feature_stds[:5]], "...")
        print(f"\nTarget (price) mean: {self.target_mean:.2f} lakhs")
        print(f"Target (price) std:  {self.target_std:.2f} lakhs")
        print("\n" + "=" * 80 + "\n")
    
    def normalize_features(self, features):
        """
        Normalize features using fitted statistics.
        
        Args:
            features: List or array of feature values
            
        Returns:
            Normalized features (mean=0, std=1)
        """
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted! Call fit() first.")
        
        features = np.array(features)
        return (features - self.feature_means) / self.feature_stds
    
    def normalize_target(self, target):
        """
        Normalize target using fitted statistics.
        
        Args:
            target: Target value or array
            
        Returns:
            Normalized target (mean=0, std=1)
        """
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted! Call fit() first.")
        
        return (target - self.target_mean) / self.target_std
    
    def denormalize_target(self, normalized_target):
        """
        Convert normalized predictions back to original scale.
        
        Args:
            normalized_target: Normalized prediction
            
        Returns:
            Original scale prediction (lakhs)
        """
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted! Call fit() first.")
        
        return normalized_target * self.target_std + self.target_mean
    
    def transform_dataset(self, dataset):
        """
        Transform entire dataset (features and targets).
        
        Args:
            dataset: List of dicts with 'features' and 'target'
            
        Returns:
            List of dicts with normalized 'features' and 'target'
        """
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted! Call fit() first.")
        
        normalized_data = []
        
        for sample in dataset:
            normalized_sample = {
                'features': self.normalize_features(sample['features']).tolist(),
                'target': self.normalize_target(sample['target']),
                'address': sample.get('address', '')  # Keep address for reference
            }
            normalized_data.append(normalized_sample)
        
        return normalized_data


def remove_outliers(data, target_key='target', z_threshold=3.0):
    """
    Remove outliers using z-score method.
    
    Args:
        data: List of dicts with target values
        target_key: Key for target value
        z_threshold: Remove samples with |z-score| > threshold
        
    Returns:
        Filtered data without extreme outliers
    """
    targets = np.array([s[target_key] for s in data])
    mean = targets.mean()
    std = targets.std()
    
    if std == 0:
        return data
    
    z_scores = np.abs((targets - mean) / std)
    
    filtered_data = [s for i, s in enumerate(data) if z_scores[i] <= z_threshold]
    
    removed = len(data) - len(filtered_data)
    if removed > 0:
        print(f"\n⚠️  Removed {removed} outliers (z-score > {z_threshold})")
        print(f"   Original: {len(data)} samples")
        print(f"   Cleaned:  {len(filtered_data)} samples\n")
    
    return filtered_data

