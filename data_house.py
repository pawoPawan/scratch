"""
DATA MODULE - Dataset Loading and Preparation
==============================================

This module provides functions to load and prepare datasets from sklearn
and other sources for training machine learning models.

HOUSE PRICE DATASET:
--------------------
CSV format with features for house price prediction:
- Categorical: POSTED_BY, BHK_OR_RK, ADDRESS
- Numerical: BHK_NO., SQUARE_FT, LONGITUDE, LATITUDE
- Binary: UNDER_CONSTRUCTION, RERA, READY_TO_MOVE, RESALE
- Target: TARGET(PRICE_IN_LACS)

NORMALIZATION:
--------------
Data is automatically normalized using z-score normalization:
- Formula: normalized = (value - mean) / std
- All features and targets scaled to mean=0, std=1
- Essential for neural network training!
"""

from sklearn import datasets
from sklearn.model_selection import train_test_split
import csv
import os
import numpy as np


class DataNormalizer:
    """
    Simple data normalizer using z-score normalization.
    
    Transforms data to have mean=0 and std=1.
    Essential for neural network training!
    """
    
    def __init__(self):
        self.feature_means = None
        self.feature_stds = None
        self.target_mean = None
        self.target_std = None
        self.fitted = False
    
    def fit(self, training_data):
        """Compute normalization statistics from training data."""
        features = np.array([s['features'] for s in training_data])
        targets = np.array([s['target'] for s in training_data])
        
        self.feature_means = features.mean(axis=0)
        self.feature_stds = features.std(axis=0)
        self.feature_stds[self.feature_stds == 0] = 1.0  # Avoid division by zero
        
        self.target_mean = targets.mean()
        self.target_std = targets.std()
        if self.target_std == 0:
            self.target_std = 1.0
        
        self.fitted = True
    
    def normalize_features(self, features):
        """Normalize features using fitted statistics."""
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted!")
        features = np.array(features)
        return (features - self.feature_means) / self.feature_stds
    
    def normalize_target(self, target):
        """Normalize target using fitted statistics."""
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted!")
        return (target - self.target_mean) / self.target_std
    
    def denormalize_target(self, normalized_target):
        """Convert normalized predictions back to original scale."""
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted!")
        return normalized_target * self.target_std + self.target_mean
    
    def transform_dataset(self, dataset, normalize_target=True):
        """Transform entire dataset."""
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted!")
        
        normalized_data = []
        for sample in dataset:
            normalized_sample = {
                'features': self.normalize_features(sample['features']).tolist(),
                'address': sample.get('address', '')
            }
            
            if normalize_target and sample.get('target') is not None:
                normalized_sample['target'] = self.normalize_target(sample['target'])
            else:
                normalized_sample['target'] = sample.get('target')
            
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
    
    return filtered_data


def load_moons_dataset(
    n_samples=800,
    noise=0.01,
    test_size=0.1,
    random_state=42,
    verbose=True
):
    """
    Load the sklearn make_moons dataset for binary classification.
    
    The make_moons dataset generates two interleaving half circles (moons),
    perfect for testing non-linear classification algorithms.
    
    Args:
        n_samples (int): Total number of samples to generate
                        Default: 800
        
        noise (float): Standard deviation of Gaussian noise added to the data
                      - 0.0: Perfect half-moons (no noise)
                      - 0.1: Moderate noise
                      - 0.3: High noise (harder to classify)
                      Default: 0.01
        
        test_size (float): Proportion of dataset to include in test split
                          Value between 0.0 and 1.0
                          Default: 0.1 (10% for testing)
        
        random_state (int): Random seed for reproducibility
                           Default: 42
        
        verbose (bool): Whether to print dataset information
                       Default: True
    
    Returns:
        tuple: (training_data, test_data) where:
            - training_data: List of training samples
                           Each sample is a dict: {'x': float, 'y': float, 'label': int}
            - test_data: List of test samples
                        Each sample is a dict: {'x': float, 'y': float, 'label': int}
    
    Example:
        >>> training_data, test_data = load_moons_dataset(n_samples=800, noise=0.01)
        >>> print(f"Training samples: {len(training_data)}")
        >>> print(f"Test samples: {len(test_data)}")
        >>> # Access first training sample
        >>> first_sample = training_data[0]
        >>> print(f"X: {first_sample['x']}, Y: {first_sample['y']}, Label: {first_sample['label']}")
    
    Dataset Structure:
        - Each sample is a dictionary with:
          * 'x': X-axis coordinate (horizontal position)
          * 'y': Y-axis coordinate (vertical position)
          * 'label': Binary class label (0 or 1)
        - Label 0: first moon, Label 1: second moon
        - The two moons are interleaved, making it a non-linear problem
    
    Notes:
        - Returns Python lists of dictionaries (not numpy arrays or Value objects)
        - Each dictionary contains float values for x, y and int for label
        - Uses sklearn's train_test_split to ensure reproducible splits
        - This is a synthetic dataset, perfect for teaching and testing
    """
    
    if verbose:
        print("\n" + "=" * 80)
        print("  LOADING SKLEARN MAKE_MOONS DATASET")
        print("=" * 80 + "\n")
    
    # Generate moon-shaped dataset
    X, y = datasets.make_moons(
        n_samples=n_samples,
        noise=noise,
        random_state=random_state
    )
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )
    
    # Calculate dataset statistics
    n_train = len(X_train)
    n_test = len(X_test)
    n_features = X_train.shape[1]
    n_classes = len(set(y))
    
    if verbose:
        print(f"Dataset: make_moons")
        print(f"  Total samples: {n_samples}")
        print(f"  Training samples: {n_train} ({100 * (1 - test_size):.0f}%)")
        print(f"  Test samples: {n_test} ({100 * test_size:.0f}%)")
        print(f"  Features: {n_features} coordinates")
        print(f"    - X = X-axis (horizontal position)")
        print(f"    - Y = Y-axis (vertical position)")
        print(f"  Classes: {n_classes} (binary classification)")
        print(f"  Noise level: {noise}")
        print(f"  Random state: {random_state}")
        
        # Show class distribution
        train_class_0 = sum(y_train == 0)
        train_class_1 = sum(y_train == 1)
        test_class_0 = sum(y_test == 0)
        test_class_1 = sum(y_test == 1)
        
        print(f"\nClass Distribution:")
        print(f"  Training - Class 0: {train_class_0}, Class 1: {train_class_1}")
        print(f"  Test     - Class 0: {test_class_0}, Class 1: {test_class_1}")
        print("\n" + "=" * 80 + "\n")
        
        # Print training data in organized format
        print("=" * 80)
        print("  TRAINING DATA")
        print("=" * 80)
        print(f"\n{'Sample #':<10} {'X (X-axis)':<15} {'Y (Y-axis)':<15} {'Label':<10}")
        print("-" * 80)
        
        for i in range(n_train):
            x, y = X_train[i]
            label = y_train[i]
            print(f"{i+1:<10} {x:<15.6f} {y:<15.6f} {label:<10}")
        
        print("-" * 80)
        print(f"Total training samples: {n_train}\n")
        
        # Print test data in organized format
        print("=" * 80)
        print("  TEST DATA")
        print("=" * 80)
        print(f"\n{'Sample #':<10} {'X (X-axis)':<15} {'Y (Y-axis)':<15} {'Label':<10}")
        print("-" * 80)
        
        for i in range(n_test):
            x, y = X_test[i]
            label = y_test[i]
            print(f"{i+1:<10} {x:<15.6f} {y:<15.6f} {label:<10}")
        
        print("-" * 80)
        print(f"Total test samples: {n_test}\n")
        print("=" * 80 + "\n")
    
    # Combine features and labels into list of dictionaries
    training_data = []
    for i in range(n_train):
        x, y = X_train[i]
        label = int(y_train[i])
        training_data.append({'x': float(x), 'y': float(y), 'label': label})
    
    test_data = []
    for i in range(n_test):
        x, y = X_test[i]
        label = int(y_test[i])
        test_data.append({'x': float(x), 'y': float(y), 'label': label})
    
    return training_data, test_data


def load_house_price_dataset(
    train_file='Dataset/Train.csv',
    test_file='Dataset/Test.csv',
    test_split=0.1,
    random_state=42,
    verbose=True,
    max_samples=None,
    normalize=True,
    remove_outliers_flag=True,
    outlier_threshold=3.0
):
    """
    Load house price dataset from CSV files with automatic preprocessing.
    
    This dataset contains real estate property information with various features
    like location, size, amenities, and price (target variable).
    
    **IMPORTANT**: Data is automatically normalized for neural network training!
    
    Args:
        train_file (str): Path to training CSV file
                         Default: 'Dataset/Train.csv'
        
        test_file (str): Path to test CSV file (for final submission)
                        Default: 'Dataset/Test.csv'
        
        test_split (float): Proportion of training data to use for validation
                           Value between 0.0 and 1.0
                           Default: 0.1 (10% for validation)
        
        random_state (int): Random seed for reproducibility
                           Default: 42
        
        verbose (bool): Whether to print dataset information
                       Default: True
        
        max_samples (int): Maximum number of samples to load (for testing)
                          None = load all data
                          Default: None
        
        normalize (bool): Whether to normalize features and targets
                         Highly recommended for neural networks!
                         Default: True
        
        remove_outliers_flag (bool): Whether to remove statistical outliers
                                    Default: True
        
        outlier_threshold (float): Z-score threshold for outlier removal
                                  Default: 3.0 (remove if |z-score| > 3)
    
    Returns:
        tuple: (training_data, validation_data, test_data, normalizer) where:
            - training_data: List of training samples for model training
            - validation_data: List of validation samples for evaluation
            - test_data: List of test samples for final prediction (no target)
            - normalizer: DataNormalizer object (or None if normalize=False)
            
            Each sample is a dict with:
                Training/Validation: {'features': list of floats, 'target': float}
                Test: {'features': list of floats, 'target': None}
            
            If normalize=True:
                - Features have mean=0, std=1
                - Targets have mean=0, std=1
                - Use normalizer.denormalize_target() to get original prices
    
    Features (in order):
        1. POSTED_BY (0=Owner, 1=Dealer, 2=Builder)
        2. UNDER_CONSTRUCTION (0=No, 1=Yes)
        3. RERA (0=No, 1=Yes)
        4. BHK_NO. (number of bedrooms)
        5. BHK_OR_RK (0=RK, 1=BHK)
        6. SQUARE_FT (area in square feet)
        7. READY_TO_MOVE (0=No, 1=Yes)
        8. RESALE (0=No, 1=Yes)
        9. LONGITUDE (location coordinate)
        10. LATITUDE (location coordinate)
        
    Target:
        TARGET(PRICE_IN_LACS): House price in lakhs (Indian currency)
    
    Example:
        >>> train_data, val_data, test_data = load_house_price_dataset()
        >>> print(f"Training: {len(train_data)}, Validation: {len(val_data)}")
        >>> first_sample = train_data[0]
        >>> print(f"Features: {first_sample['features']}")
        >>> print(f"Price: {first_sample['target']} lakhs")
    """
    
    if verbose:
        print("\n" + "=" * 80)
        print("  LOADING HOUSE PRICE DATASET FROM CSV")
        print("=" * 80 + "\n")
    
    # ==========================================================================
    # LOAD TRAINING DATA
    # ==========================================================================
    if not os.path.exists(train_file):
        raise FileNotFoundError(f"Training file not found: {train_file}")
    
    training_samples = []
    
    if verbose:
        print(f"Loading training data from: {train_file}")
    
    with open(train_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for i, row in enumerate(reader):
            if max_samples and i >= max_samples:
                break
            
            # Parse categorical features
            posted_by_map = {'Owner': 0, 'Dealer': 1, 'Builder': 2}
            posted_by = posted_by_map.get(row['POSTED_BY'], 0)
            
            bhk_or_rk_map = {'RK': 0, 'BHK': 1}
            bhk_or_rk = bhk_or_rk_map.get(row['BHK_OR_RK'], 1)
            
            # Extract numerical features
            features = [
                float(posted_by),
                float(row['UNDER_CONSTRUCTION']),
                float(row['RERA']),
                float(row['BHK_NO.']),
                float(bhk_or_rk),
                float(row['SQUARE_FT']),
                float(row['READY_TO_MOVE']),
                float(row['RESALE']),
                float(row['LONGITUDE']),
                float(row['LATITUDE'])
            ]
            
            target = float(row['TARGET(PRICE_IN_LACS)'])
            
            training_samples.append({
                'features': features,
                'target': target,
                'address': row['ADDRESS']  # Keep for reference
            })
    
    # Split training data into train/validation
    n_train = len(training_samples)
    n_val = int(n_train * test_split)
    
    # Shuffle and split
    import random
    random.seed(random_state)
    random.shuffle(training_samples)
    
    validation_data = training_samples[:n_val]
    training_data = training_samples[n_val:]
    
    if verbose:
        print(f"  ✓ Loaded {n_train} samples from training CSV")
        print(f"  ✓ Split into: {len(training_data)} training, {len(validation_data)} validation")
    
    # ==========================================================================
    # LOAD TEST DATA (for final predictions)
    # ==========================================================================
    test_data = []
    
    if os.path.exists(test_file):
        if verbose:
            print(f"\nLoading test data from: {test_file}")
        
        with open(test_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for i, row in enumerate(reader):
                if max_samples and i >= max_samples:
                    break
                
                # Parse categorical features (same as training)
                posted_by_map = {'Owner': 0, 'Dealer': 1, 'Builder': 2}
                posted_by = posted_by_map.get(row['POSTED_BY'], 0)
                
                bhk_or_rk_map = {'RK': 0, 'BHK': 1}
                bhk_or_rk = bhk_or_rk_map.get(row['BHK_OR_RK'], 1)
                
                # Extract numerical features
                features = [
                    float(posted_by),
                    float(row['UNDER_CONSTRUCTION']),
                    float(row['RERA']),
                    float(row['BHK_NO.']),
                    float(bhk_or_rk),
                    float(row['SQUARE_FT']),
                    float(row['READY_TO_MOVE']),
                    float(row['RESALE']),
                    float(row['LONGITUDE']),
                    float(row['LATITUDE'])
                ]
                
                test_data.append({
                    'features': features,
                    'target': None,  # No target in test data
                    'address': row['ADDRESS']  # Keep for reference
                })
        
        if verbose:
            print(f"  ✓ Loaded {len(test_data)} samples from test CSV (no targets)")
    else:
        if verbose:
            print(f"\n⚠ Test file not found: {test_file} (skipping)")
    
    # ==========================================================================
    # DATASET STATISTICS
    # ==========================================================================
    if verbose:
        print("\n" + "=" * 80)
        print("  DATASET STATISTICS")
        print("=" * 80 + "\n")
        
        print(f"Dataset: House Price Prediction")
        print(f"  Training samples: {len(training_data)} ({100 * (1 - test_split):.0f}%)")
        print(f"  Validation samples: {len(validation_data)} ({100 * test_split:.0f}%)")
        print(f"  Test samples: {len(test_data)} (for final predictions)")
        print(f"  Features per sample: {len(training_data[0]['features'])}")
        print(f"  Target: House price in lakhs (Indian currency)")
        
        # Feature statistics
        print(f"\nFeatures (10 total):")
        feature_names = [
            "1. POSTED_BY (0=Owner, 1=Dealer, 2=Builder)",
            "2. UNDER_CONSTRUCTION (binary)",
            "3. RERA (binary)",
            "4. BHK_NO. (number of bedrooms)",
            "5. BHK_OR_RK (0=RK, 1=BHK)",
            "6. SQUARE_FT (area)",
            "7. READY_TO_MOVE (binary)",
            "8. RESALE (binary)",
            "9. LONGITUDE (location)",
            "10. LATITUDE (location)"
        ]
        for fname in feature_names:
            print(f"  {fname}")
        
        # Target statistics (training only)
        targets = [s['target'] for s in training_data]
        print(f"\nTarget Statistics (Training):")
        print(f"  Min price: {min(targets):.2f} lakhs")
        print(f"  Max price: {max(targets):.2f} lakhs")
        print(f"  Mean price: {sum(targets)/len(targets):.2f} lakhs")
        
        # Show first few samples
        print(f"\n" + "=" * 80)
        print("  SAMPLE DATA (First 5 Training Samples)")
        print("=" * 80 + "\n")
        
        for i in range(min(5, len(training_data))):
            sample = training_data[i]
            print(f"Sample {i+1}:")
            print(f"  Address: {sample['address']}")
            print(f"  Features: {[f'{f:.2f}' for f in sample['features'][:6]]}... (showing first 6)")
            print(f"  Target: {sample['target']:.2f} lakhs")
            print()
        
        print("=" * 80 + "\n")
    
    # ==========================================================================
    # DATA PREPROCESSING: Outlier Removal and Normalization
    # ==========================================================================
    normalizer = None
    
    if remove_outliers_flag or normalize:
        if verbose:
            print("=" * 80)
            print("  DATA PREPROCESSING")
            print("=" * 80 + "\n")
    
    # Step 1: Remove outliers
    if remove_outliers_flag:
        if verbose:
            print(f"Step 1: Removing outliers (z-score > {outlier_threshold})...")
            print(f"  Training (before):   {len(training_data)} samples")
            print(f"  Validation (before): {len(validation_data)} samples")
        
        original_train_count = len(training_data)
        original_val_count = len(validation_data)
        
        training_data = remove_outliers(training_data, target_key='target', z_threshold=outlier_threshold)
        validation_data = remove_outliers(validation_data, target_key='target', z_threshold=outlier_threshold)
        
        removed_train = original_train_count - len(training_data)
        removed_val = original_val_count - len(validation_data)
        
        if verbose:
            print(f"  Training (after):    {len(training_data)} samples (removed {removed_train})")
            print(f"  Validation (after):  {len(validation_data)} samples (removed {removed_val})")
            print(f"  ✓ Outlier removal complete!\n")
    
    # Step 2: Normalize features and targets
    if normalize:
        if verbose:
            print("Step 2: Normalizing features and targets...")
        
        # Create and fit normalizer on training data
        normalizer = DataNormalizer()
        normalizer.fit(training_data)
        
        if verbose:
            print(f"  Feature means: {[f'{m:.2f}' for m in normalizer.feature_means[:5]]} ...")
            print(f"  Feature stds:  {[f'{s:.2f}' for s in normalizer.feature_stds[:5]]} ...")
            print(f"  Target mean:   {normalizer.target_mean:.2f} lakhs")
            print(f"  Target std:    {normalizer.target_std:.2f} lakhs")
        
        # Transform all datasets
        training_data = normalizer.transform_dataset(training_data, normalize_target=True)
        validation_data = normalizer.transform_dataset(validation_data, normalize_target=True)
        
        # Transform test data (features only, no targets)
        if len(test_data) > 0:
            test_data = normalizer.transform_dataset(test_data, normalize_target=False)
        
        if verbose:
            print(f"  ✓ Normalization complete!")
            print(f"  - All features: mean=0, std=1")
            print(f"  - All targets: mean=0, std=1")
            print(f"  - Use normalizer.denormalize_target() to get original prices")
            print("\n" + "=" * 80 + "\n")
    
    elif verbose and (remove_outliers_flag or normalize):
        print("=" * 80 + "\n")
    
    return training_data, validation_data, test_data, normalizer


if __name__ == "__main__":
    # Use smaller dataset for demonstration (easier to view all data)
    training_data, test_data = load_moons_dataset(
        n_samples=20,
        noise=0.01,
        test_size=0.2,
        random_state=42,
        verbose=True
    )
    
    # Display sample access
    print("\n" + "=" * 80)
    print("  ACCESSING DATA")
    print("=" * 80 + "\n")
    
    print(f"Training data length: {len(training_data)}")
    print(f"Test data length: {len(test_data)}")
    print(f"\nFirst training sample: {training_data[0]}")
    print(f"First test sample: {test_data[0]}")
    print("\n" + "=" * 80 + "\n")
