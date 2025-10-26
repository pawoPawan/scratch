"""
Visualization module for neural network predictions.

This module provides functions to visualize model predictions and performance.
"""

import matplotlib.pyplot as plt
import numpy as np
from value import Value


def visualize_moon_curves(model, test_data_list, predictions_list, true_output_list):
    """
    Visualize the learned moon curves and decision boundary.
    
    This shows:
    1. The two learned curves (one for each label 0 and 1)
    2. The "decision boundary" region between the two curves
    3. How well the model predicts on test data
    
    Args:
        model: Trained model that takes [x, label] and predicts y
        test_data_list: List of dicts with 'x', 'label' keys
        predictions_list: List of dicts with predicted y values
        true_output_list: List of dicts with true y values
    """
    print("\n" + "=" * 80)
    print("  CREATING MOON CURVES AND DECISION BOUNDARY VISUALIZATION")
    print("=" * 80 + "\n")
    
    # Extract test data
    x_test = np.array([item['x'] for item in test_data_list])
    labels_test = np.array([item['label'] for item in test_data_list])
    y_test_true = np.array([item['y'] for item in true_output_list])
    y_test_pred = np.array([item['y'] for item in predictions_list])
    
    # Calculate prediction error
    errors = np.abs(y_test_pred - y_test_true)
    mean_error = np.mean(errors)
    
    # ==========================================================================
    # GENERATE PREDICTED CURVES FOR BOTH LABELS (WITH VALIDATION)
    # ==========================================================================
    # Determine the range of x values from test data (stay within data range)
    x_min, x_max = x_test.min(), x_test.max()
    
    # Create a dense set of x values for smooth curves
    x_curve_full = np.linspace(x_min, x_max, 200)
    
    print(f"Generating predicted curves for both moons (evaluating {len(x_curve_full)} points per moon)...")
    
    # Predict y values for both labels
    y_pred_label0_full = []
    y_pred_label1_full = []
    
    for x_val in x_curve_full:
        # Predict for label 0
        input_data = [Value(float(x_val)), Value(0.0)]
        output = model(input_data)
        y_pred_label0_full.append(output.data if hasattr(output, 'data') else float(output))
        
        # Predict for label 1
        input_data = [Value(float(x_val)), Value(1.0)]
        output = model(input_data)
        y_pred_label1_full.append(output.data if hasattr(output, 'data') else float(output))
    
    y_pred_label0_full = np.array(y_pred_label0_full)
    y_pred_label1_full = np.array(y_pred_label1_full)
    
    # ==========================================================================
    # VALIDATE X VALUES: Filter out regions with poor predictions (>20% error)
    # ==========================================================================
    print("Validating predictions and filtering invalid regions...")
    
    valid_mask_label0 = np.ones(len(x_curve_full), dtype=bool)
    valid_mask_label1 = np.ones(len(x_curve_full), dtype=bool)
    
    # For each x in curve, check if we have nearby test data to validate
    error_threshold = 0.20  # 20% error threshold
    
    for i, x_val in enumerate(x_curve_full):
        # Find test points near this x value (within 0.2 range)
        nearby_label0 = np.where((labels_test == 0) & (np.abs(x_test - x_val) < 0.2))[0]
        nearby_label1 = np.where((labels_test == 1) & (np.abs(x_test - x_val) < 0.2))[0]
        
        # Validate label 0 predictions
        if len(nearby_label0) > 0:
            # Check if prediction error is reasonable
            nearby_errors = np.abs(y_test_pred[nearby_label0] - y_test_true[nearby_label0])
            avg_nearby_error = np.mean(nearby_errors)
            max_allowed_error = error_threshold * np.abs(y_test_true[nearby_label0].mean())
            
            if avg_nearby_error > max_allowed_error:
                valid_mask_label0[i] = False
        else:
            # No nearby data - check if too far from any data point
            min_dist = np.min(np.abs(x_test[labels_test == 0] - x_val))
            if min_dist > 0.3:  # Too far from any data
                valid_mask_label0[i] = False
        
        # Validate label 1 predictions
        if len(nearby_label1) > 0:
            nearby_errors = np.abs(y_test_pred[nearby_label1] - y_test_true[nearby_label1])
            avg_nearby_error = np.mean(nearby_errors)
            max_allowed_error = error_threshold * np.abs(y_test_true[nearby_label1].mean())
            
            if avg_nearby_error > max_allowed_error:
                valid_mask_label1[i] = False
        else:
            # No nearby data - check if too far from any data point
            min_dist = np.min(np.abs(x_test[labels_test == 1] - x_val))
            if min_dist > 0.3:  # Too far from any data
                valid_mask_label1[i] = False
    
    # Apply masks to filter invalid regions
    x_curve_label0 = x_curve_full[valid_mask_label0]
    y_pred_label0 = y_pred_label0_full[valid_mask_label0]
    
    x_curve_label1 = x_curve_full[valid_mask_label1]
    y_pred_label1 = y_pred_label1_full[valid_mask_label1]
    
    filtered_count_0 = (~valid_mask_label0).sum()
    filtered_count_1 = (~valid_mask_label1).sum()
    
    print(f"✓ Curves generated and validated!")
    print(f"  - Label 0: Filtered {filtered_count_0}/{len(x_curve_full)} points (error > 20% or no nearby data)")
    print(f"  - Label 1: Filtered {filtered_count_1}/{len(x_curve_full)} points (error > 20% or no nearby data)")
    
    # ==========================================================================
    # CREATE VISUALIZATION
    # ==========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # --------------------------------------------------------------------------
    # PLOT 1: Learned Moon Curves and Decision Boundary
    # --------------------------------------------------------------------------
    # Plot predicted curves (only validated regions)
    ax1.plot(x_curve_label0, y_pred_label0, 'b-', linewidth=4, label='Learned Moon 0 (Label=0)', alpha=0.9)
    ax1.plot(x_curve_label1, y_pred_label1, 'r-', linewidth=4, label='Learned Moon 1 (Label=1)', alpha=0.9)
    
    # Calculate decision boundary only where both curves are valid
    # Find common x values (interpolate if needed)
    x_common = np.intersect1d(
        np.round(x_curve_label0, 3), 
        np.round(x_curve_label1, 3)
    )
    
    if len(x_common) > 10:  # Only draw if we have enough common points
        # Interpolate to get y values at common x points
        y0_common = np.interp(x_common, x_curve_label0, y_pred_label0)
        y1_common = np.interp(x_common, x_curve_label1, y_pred_label1)
        
        # Fill the region between the two curves (decision boundary region)
        ax1.fill_between(x_common, y0_common, y1_common, 
                         alpha=0.25, color='purple', label='Decision Boundary Region')
        
        # Plot the midpoint (actual decision boundary)
        y_midpoint = (y0_common + y1_common) / 2
        ax1.plot(x_common, y_midpoint, 'g--', linewidth=3, label='Decision Boundary (midpoint)', alpha=0.8)
    
    # Plot test data points to show what the model learned
    ax1.scatter(x_test[labels_test == 0], y_test_true[labels_test == 0],
               c='blue', s=100, alpha=0.7, edgecolors='darkblue', linewidth=2,
               label='Test Data (Label 0)', marker='o', zorder=5)
    ax1.scatter(x_test[labels_test == 1], y_test_true[labels_test == 1],
               c='red', s=100, alpha=0.7, edgecolors='darkred', linewidth=2,
               label='Test Data (Label 1)', marker='s', zorder=5)
    
    ax1.set_xlabel('X Coordinate', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Y Coordinate', fontsize=13, fontweight='bold')
    ax1.set_title(f'Learned Moon Curves and Decision Boundary\nModel learns: Given (X, Label) → Predict Y', 
                 fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # --------------------------------------------------------------------------
    # PLOT 2: Test Data Predictions with Decision Boundary
    # --------------------------------------------------------------------------
    # Plot predicted curves (only validated regions)
    ax2.plot(x_curve_label0, y_pred_label0, 'b-', linewidth=3, label='Predicted Moon 0', alpha=0.8)
    ax2.plot(x_curve_label1, y_pred_label1, 'r-', linewidth=3, label='Predicted Moon 1', alpha=0.8)
    
    # Fill the decision boundary region (only where both are valid)
    if len(x_common) > 10:
        ax2.fill_between(x_common, y0_common, y1_common, 
                         alpha=0.2, color='purple', label='Decision Boundary Region')
        
        # Plot the midpoint decision boundary
        ax2.plot(x_common, y_midpoint, 'g--', linewidth=2, label='Decision Boundary', alpha=0.7)
    
    # Plot test data - true points
    ax2.scatter(x_test[labels_test == 0], y_test_true[labels_test == 0],
               c='blue', s=100, alpha=0.7, edgecolors='darkblue', linewidth=2,
               label='Test Data (Label 0)', marker='o')
    ax2.scatter(x_test[labels_test == 1], y_test_true[labels_test == 1],
               c='red', s=100, alpha=0.7, edgecolors='darkred', linewidth=2,
               label='Test Data (Label 1)', marker='s')
    
    # Plot test predictions as smaller markers
    ax2.scatter(x_test[labels_test == 0], y_test_pred[labels_test == 0],
               c='cyan', s=50, alpha=0.8, marker='x', linewidth=2,
               label='Predictions (Label 0)')
    ax2.scatter(x_test[labels_test == 1], y_test_pred[labels_test == 1],
               c='orange', s=50, alpha=0.8, marker='x', linewidth=2,
               label='Predictions (Label 1)')
    
    # Draw lines connecting true and predicted points
    for i in range(len(x_test)):
        ax2.plot([x_test[i], x_test[i]], [y_test_true[i], y_test_pred[i]], 
                'gray', alpha=0.3, linestyle=':', linewidth=1)
    
    ax2.set_xlabel('X Coordinate', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Y Coordinate', fontsize=13, fontweight='bold')
    ax2.set_title(f'Test Data Predictions\nMean Absolute Error: {mean_error:.6f}', 
                 fontsize=14, fontweight='bold')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('graph/moon_curves_decision_boundary.png', dpi=150, bbox_inches='tight')
    print("✓ Plot saved: graph/moon_curves_decision_boundary.png")
    plt.close()
    
    print(f"\n✓ Visualization complete!")
    print(f"  - Mean Absolute Error: {mean_error:.6f}")
    print(f"  - Blue curve: Model's learned shape for Moon 0 (validated regions only)")
    print(f"  - Red curve: Model's learned shape for Moon 1 (validated regions only)")
    print(f"  - Purple region: Decision boundary region between the two moons")
    print(f"  - Green dashed line: Midpoint between curves (actual decision boundary)")
    print(f"\nValidation criteria:")
    print(f"  - Only showing x regions with nearby test data (within 0.2)")
    print(f"  - Filtered out regions with >20% prediction error")
    print(f"  - Excluded regions >0.3 units away from any data point")
    print(f"\nThe decision boundary represents where the model transitions")
    print(f"from predicting Moon 0 to Moon 1 coordinates.\n")


def visualize_house_price_predictions(
    true_prices, 
    predicted_prices, 
    validation_data=None,
    output_file='graph/house_price_predictions.png'
):
    """
    Visualize house price predictions for regression tasks.
    
    Creates a comprehensive visualization showing:
    1. True vs Predicted prices scatter plot
    2. Residual errors distribution
    3. Error analysis by price range
    4. Prediction accuracy metrics
    
    Args:
        true_prices: List or array of true house prices
        predicted_prices: List or array of predicted house prices
        validation_data: Optional list of validation samples (with 'address' field)
        output_file: Path to save the visualization
    """
    print("\n" + "=" * 80)
    print("  CREATING HOUSE PRICE PREDICTION VISUALIZATION")
    print("=" * 80 + "\n")
    
    # Convert to numpy arrays
    true_prices = np.array(true_prices)
    predicted_prices = np.array(predicted_prices)
    
    # Calculate errors and metrics
    errors = predicted_prices - true_prices
    abs_errors = np.abs(errors)
    percentage_errors = (abs_errors / true_prices) * 100
    
    mae = np.mean(abs_errors)
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(percentage_errors)
    
    # Create figure with 4 subplots
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # ==========================================================================
    # PLOT 1: True vs Predicted Prices (Scatter Plot)
    # ==========================================================================
    ax1 = fig.add_subplot(gs[0, :])
    
    # Scatter plot
    ax1.scatter(true_prices, predicted_prices, alpha=0.6, s=50, c='blue', edgecolors='darkblue', linewidth=0.5)
    
    # Perfect prediction line (y=x)
    min_price = min(true_prices.min(), predicted_prices.min())
    max_price = max(true_prices.max(), predicted_prices.max())
    ax1.plot([min_price, max_price], [min_price, max_price], 'r--', linewidth=3, label='Perfect Prediction', alpha=0.8)
    
    # ±20% error bands
    ax1.fill_between([min_price, max_price], 
                     [min_price * 0.8, max_price * 0.8], 
                     [min_price * 1.2, max_price * 1.2],
                     alpha=0.1, color='green', label='±20% Error Band')
    
    ax1.set_xlabel('True Price (lakhs)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Predicted Price (lakhs)', fontsize=13, fontweight='bold')
    ax1.set_title(f'House Price Predictions: True vs Predicted\nMAE: {mae:.2f} lakhs | RMSE: {rmse:.2f} lakhs | MAPE: {mape:.2f}%', 
                 fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Add R² score annotation
    correlation = np.corrcoef(true_prices, predicted_prices)[0, 1]
    r_squared = correlation ** 2
    ax1.text(0.98, 0.02, f'R² = {r_squared:.4f}\nCorrelation = {correlation:.4f}', 
            transform=ax1.transAxes, fontsize=11, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # ==========================================================================
    # PLOT 2: Residual Errors (Histogram)
    # ==========================================================================
    ax2 = fig.add_subplot(gs[1, 0])
    
    ax2.hist(errors, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    ax2.axvline(np.mean(errors), color='green', linestyle='--', linewidth=2, label=f'Mean Error: {np.mean(errors):.2f}')
    
    ax2.set_xlabel('Prediction Error (lakhs)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax2.set_title('Error Distribution (Residuals)', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # ==========================================================================
    # PLOT 3: Percentage Errors (Histogram)
    # ==========================================================================
    ax3 = fig.add_subplot(gs[1, 1])
    
    ax3.hist(percentage_errors, bins=50, color='coral', alpha=0.7, edgecolor='black')
    ax3.axvline(mape, color='red', linestyle='--', linewidth=2, label=f'MAPE: {mape:.2f}%')
    ax3.axvline(20, color='green', linestyle='--', linewidth=2, alpha=0.5, label='20% Target')
    
    ax3.set_xlabel('Percentage Error (%)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax3.set_title('Percentage Error Distribution', fontsize=13, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # ==========================================================================
    # PLOT 4: Error Analysis by Price Range
    # ==========================================================================
    ax4 = fig.add_subplot(gs[2, 0])
    
    # Divide into price bins
    n_bins = 10
    price_bins = np.linspace(true_prices.min(), true_prices.max(), n_bins + 1)
    bin_centers = (price_bins[:-1] + price_bins[1:]) / 2
    bin_errors = []
    
    for i in range(n_bins):
        mask = (true_prices >= price_bins[i]) & (true_prices < price_bins[i + 1])
        if mask.sum() > 0:
            bin_errors.append(np.mean(abs_errors[mask]))
        else:
            bin_errors.append(0)
    
    ax4.bar(bin_centers, bin_errors, width=(price_bins[1] - price_bins[0]) * 0.8, 
           color='teal', alpha=0.7, edgecolor='black')
    ax4.axhline(mae, color='red', linestyle='--', linewidth=2, label=f'Overall MAE: {mae:.2f}')
    
    ax4.set_xlabel('True Price Range (lakhs)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Mean Absolute Error (lakhs)', fontsize=12, fontweight='bold')
    ax4.set_title('Error by Price Range', fontsize=13, fontweight='bold')
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # ==========================================================================
    # PLOT 5: Best and Worst Predictions
    # ==========================================================================
    ax5 = fig.add_subplot(gs[2, 1])
    
    # Find best and worst predictions
    sorted_indices = np.argsort(percentage_errors)
    best_5 = sorted_indices[:5]
    worst_5 = sorted_indices[-5:]
    
    # Create data for plotting
    categories = ['Best 5 (Avg)', 'Worst 5 (Avg)', 'Overall']
    avg_errors = [
        np.mean(percentage_errors[best_5]),
        np.mean(percentage_errors[worst_5]),
        mape
    ]
    colors_bar = ['green', 'red', 'blue']
    
    bars = ax5.bar(categories, avg_errors, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)
    
    # Add value labels on bars
    for bar, val in zip(bars, avg_errors):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax5.set_ylabel('Percentage Error (%)', fontsize=12, fontweight='bold')
    ax5.set_title('Best vs Worst Predictions', fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # ==========================================================================
    # SAVE AND DISPLAY STATISTICS
    # ==========================================================================
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved: {output_file}")
    plt.close()
    
    # Print detailed statistics
    print(f"\n✓ Visualization complete!")
    print(f"\n" + "=" * 80)
    print("  PREDICTION STATISTICS")
    print("=" * 80)
    print(f"\nSamples: {len(true_prices)}")
    print(f"\nAccuracy Metrics:")
    print(f"  - Mean Absolute Error (MAE): {mae:.2f} lakhs")
    print(f"  - Root Mean Squared Error (RMSE): {rmse:.2f} lakhs")
    print(f"  - Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    print(f"  - R² Score: {r_squared:.4f}")
    print(f"  - Correlation: {correlation:.4f}")
    
    print(f"\nError Range:")
    print(f"  - Min error: {abs_errors.min():.2f} lakhs ({percentage_errors.min():.2f}%)")
    print(f"  - Max error: {abs_errors.max():.2f} lakhs ({percentage_errors.max():.2f}%)")
    print(f"  - Median error: {np.median(abs_errors):.2f} lakhs ({np.median(percentage_errors):.2f}%)")
    
    # Count predictions within error thresholds
    within_10pct = (percentage_errors <= 10).sum()
    within_20pct = (percentage_errors <= 20).sum()
    within_30pct = (percentage_errors <= 30).sum()
    
    print(f"\nPrediction Accuracy:")
    print(f"  - Within 10% error: {within_10pct}/{len(true_prices)} ({100*within_10pct/len(true_prices):.1f}%)")
    print(f"  - Within 20% error: {within_20pct}/{len(true_prices)} ({100*within_20pct/len(true_prices):.1f}%)")
    print(f"  - Within 30% error: {within_30pct}/{len(true_prices)} ({100*within_30pct/len(true_prices):.1f}%)")
    
    # Show best and worst predictions with addresses if available
    if validation_data:
        print(f"\n" + "=" * 80)
        print("  BEST PREDICTIONS (Top 3)")
        print("=" * 80)
        for i, idx in enumerate(best_5[:3]):
            addr = validation_data[idx].get('address', 'N/A')
            print(f"\n{i+1}. {addr}")
            print(f"   True: {true_prices[idx]:.2f} lakhs | Predicted: {predicted_prices[idx]:.2f} lakhs")
            print(f"   Error: {abs_errors[idx]:.2f} lakhs ({percentage_errors[idx]:.2f}%)")
        
        print(f"\n" + "=" * 80)
        print("  WORST PREDICTIONS (Top 3)")
        print("=" * 80)
        for i, idx in enumerate(worst_5[-3:]):
            addr = validation_data[idx].get('address', 'N/A')
            print(f"\n{i+1}. {addr}")
            print(f"   True: {true_prices[idx]:.2f} lakhs | Predicted: {predicted_prices[idx]:.2f} lakhs")
            print(f"   Error: {abs_errors[idx]:.2f} lakhs ({percentage_errors[idx]:.2f}%)")
    
    print("\n" + "=" * 80 + "\n")

