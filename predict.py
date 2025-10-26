#!/usr/bin/env python3
"""
Command-line interface for making predictions with trained model.

Usage:
    python predict.py 1.5                         # Single prediction
    python predict.py 1.5 0.3 0.8                # Multiple predictions
    python predict.py --model trained_model.json  # Specify model file
    python predict.py --interactive               # Interactive mode
"""

import sys
import argparse
from model import load_model
from value import Value


def interactive_mode(model, threshold=0.5):
    """
    Interactive mode for continuous predictions.
    
    Args:
        model: Loaded model
        threshold: Classification threshold
    """
    print("\n" + "=" * 80)
    print("  INTERACTIVE PREDICTION MODE")
    print("=" * 80)
    print("\nEnter a number (x1), or 'q' to quit")
    print(f"Classification threshold: {threshold}")
    print("-" * 80 + "\n")
    
    while True:
        try:
            # Get input from user
            user_input = input("Enter x1 (or 'q' to quit): ").strip()
            
            # Check for quit command
            if user_input.lower() in ['q', 'quit', 'exit']:
                print("\nExiting interactive mode. Goodbye!")
                break
            
            # Parse input
            try:
                x1 = float(user_input)
            except ValueError:
                print("❌ Error: Invalid number format. Please enter a valid number\n")
                continue
            
            # Make prediction
            input_data = [Value(x1)]
            raw_output = model(input_data).data
            pred_class = 1 if raw_output > threshold else 0
            
            # Display result
            print(f"\n  Input: {x1:.2f}")
            print(f"  Raw Output: {raw_output:.4f}")
            print(f"  Predicted Class: {pred_class}")
            print(f"  Confidence: {'High' if abs(raw_output - 0.5) > 0.3 else 'Medium' if abs(raw_output - 0.5) > 0.1 else 'Low'}")
            print()
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Exiting...")
            break
        except EOFError:
            print("\n\nEnd of input. Exiting...")
            break


def main():
    parser = argparse.ArgumentParser(
        description='Make predictions using a trained model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                          # Prompt for model and enter interactive mode
  %(prog)s 1.5                      # Predict for single input (x1=1.5)
  %(prog)s 1.5 0.3 0.8              # Predict for multiple inputs
  %(prog)s 1.5 --threshold 0.7      # Use custom classification threshold
  %(prog)s 1.5 --raw                # Show only raw output value
  %(prog)s --interactive            # Interactive mode (keep entering inputs)
        """
    )
    
    parser.add_argument(
        'inputs', 
        type=float, 
        nargs='*',
        help='Input values (x1). Can provide multiple values for batch prediction.'
    )
    
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Interactive mode: continuously prompt for inputs'
    )
    
    parser.add_argument(
        '--model', '-m',
        default=None,
        help='Path to saved model file (default: trained_model.json or prompt)'
    )
    
    parser.add_argument(
        '--threshold', '-t',
        type=float,
        default=0.5,
        help='Classification threshold (default: 0.5)'
    )
    
    parser.add_argument(
        '--raw', '-r',
        action='store_true',
        help='Output only raw prediction values (no formatting)'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress model loading messages'
    )
    
    args = parser.parse_args()
    
    # If no arguments at all, enter interactive mode with model prompt
    if len(sys.argv) == 1:
        args.interactive = True
    
    # Validate inputs
    if not args.interactive and len(args.inputs) == 0:
        parser.error("the following arguments are required: inputs (or use --interactive)")
    
    # Prompt for model name if not provided
    if args.model is None:
        if args.interactive and not args.quiet:
            print("=" * 80)
            print("  MODEL SELECTION")
            print("=" * 80 + "\n")
            model_input = input("Enter model filename (press Enter for 'trained_model.json'): ").strip()
            args.model = model_input if model_input else 'trained_model.json'
            print()
        else:
            args.model = 'trained_model.json'
    
    # Load model
    if not args.quiet:
        print("=" * 80)
        print("  LOADING MODEL")
        print("=" * 80 + "\n")
    
    try:
        model = load_model(args.model)
    except FileNotFoundError:
        print(f"Error: Model file '{args.model}' not found")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # If interactive mode, start interactive session
    if args.interactive:
        interactive_mode(model, threshold=args.threshold)
        return
    
    # Make predictions
    if not args.quiet and not args.raw:
        print("=" * 80)
        print("  PREDICTIONS")
        print("=" * 80 + "\n")
        print(f"{'Input (X1)':<15} {'Raw Output':<15} {'Class (threshold={:.1f})':<25}".format(args.threshold))
        print("-" * 55)
    
    predictions = []
    for x1 in args.inputs:
        input_data = [Value(x1)]
        raw_output = model(input_data).data
        pred_class = 1 if raw_output > args.threshold else 0
        predictions.append((raw_output, pred_class))
        
        if args.raw:
            print(f"{raw_output:.6f}")
        elif not args.quiet:
            print(f"{x1:<15.2f} {raw_output:<15.4f} {pred_class:<25}")
    
    if not args.quiet and not args.raw:
        print("-" * 55)
        print(f"\nTotal predictions: {len(predictions)}\n")


if __name__ == "__main__":
    main()

