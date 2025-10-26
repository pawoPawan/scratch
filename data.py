"""
DATA MODULE - Dataset Loading and Preparation
==============================================

This module provides functions to load and prepare datasets from sklearn
and other sources for training machine learning models.

COORDINATE SYSTEM:
------------------
All datasets return features in [X, Y] format where:
- X = X-axis coordinate (horizontal position)
- Y = Y-axis coordinate (vertical position)
"""

from sklearn import datasets
from sklearn.model_selection import train_test_split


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
