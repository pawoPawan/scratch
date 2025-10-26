"""
Live Training Visualization Module
====================================

Visualizes neural network training in real-time, showing:
- Network architecture (layers and neurons)
- Weight values and changes
- Bias values and changes
- Gradient magnitudes
- Training loss over epochs

Usage:
    from live_training_viz import LiveTrainingVisualizer
    
    viz = LiveTrainingVisualizer(model)
    viz.start()
    
    # During training loop:
    viz.update(epoch, loss, model)
    
    viz.finish()
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import numpy as np
from collections import deque
import time


class LiveTrainingVisualizer:
    """
    Real-time visualization of neural network training process.
    
    Shows:
    - Network architecture with neurons
    - Weight distributions
    - Gradient magnitudes
    - Training loss curve
    - Parameter statistics
    """
    
    def __init__(self, model, max_history=100, update_interval=1):
        """
        Initialize the live training visualizer.
        
        Args:
            model: MLP model to visualize
            max_history: Maximum number of epochs to keep in history
            update_interval: Update visualization every N epochs
        """
        self.model = model
        self.max_history = max_history
        self.update_interval = update_interval
        
        # Training history
        self.epochs = deque(maxlen=max_history)
        self.losses = deque(maxlen=max_history)
        self.weight_stats = deque(maxlen=max_history)
        self.grad_stats = deque(maxlen=max_history)
        
        # Network structure info
        self.layers = []
        self.extract_network_structure()
        
        # Visualization state
        self.fig = None
        self.axes = None
        self.is_running = False
        self.last_update_time = 0
        
    def extract_network_structure(self):
        """Extract network structure from model."""
        self.layers = []
        
        # Input layer
        if hasattr(self.model, 'layers') and len(self.model.layers) > 0:
            first_layer = self.model.layers[0]
            if hasattr(first_layer, 'neurons') and len(first_layer.neurons) > 0:
                first_neuron = first_layer.neurons[0]
                n_inputs = len(first_neuron.w)
                self.layers.append({'type': 'input', 'size': n_inputs})
        
        # Hidden and output layers
        if hasattr(self.model, 'layers'):
            for layer in self.model.layers:
                n_neurons = len(layer.neurons)
                self.layers.append({'type': 'hidden', 'size': n_neurons})
    
    def start(self):
        """Initialize and show the visualization window."""
        plt.ion()  # Interactive mode
        
        # Create figure with subplots
        self.fig = plt.figure(figsize=(20, 12))
        self.fig.suptitle('Live Neural Network Training Visualization', 
                         fontsize=16, fontweight='bold')
        
        # Create grid for subplots
        gs = self.fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Subplot 1: Network Architecture (large, spans 2 rows)
        self.ax_network = self.fig.add_subplot(gs[:2, 0])
        
        # Subplot 2: Loss Curve
        self.ax_loss = self.fig.add_subplot(gs[0, 1])
        
        # Subplot 3: Weight Distribution
        self.ax_weights = self.fig.add_subplot(gs[0, 2])
        
        # Subplot 4: Gradient Magnitudes
        self.ax_grads = self.fig.add_subplot(gs[1, 1])
        
        # Subplot 5: Weight Statistics
        self.ax_weight_stats = self.fig.add_subplot(gs[1, 2])
        
        # Subplot 6: Parameter Summary Table
        self.ax_summary = self.fig.add_subplot(gs[2, :])
        self.ax_summary.axis('off')
        
        self.is_running = True
        plt.show()
        plt.pause(0.1)
        
        print("\n" + "=" * 80)
        print("  LIVE TRAINING VISUALIZATION STARTED")
        print("=" * 80)
        print("  - Network architecture will be displayed")
        print("  - Weights, biases, and gradients will update in real-time")
        print("  - Keep the window open to see live updates")
        print("=" * 80 + "\n")
    
    def update(self, epoch, loss, model):
        """
        Update visualization with current training state.
        
        Args:
            epoch: Current epoch number
            loss: Current loss value
            model: Current model state
        """
        if not self.is_running:
            return
        
        # Update only at specified intervals to avoid slowdown
        if epoch % self.update_interval != 0:
            return
        
        # Rate limiting - don't update too frequently
        current_time = time.time()
        if current_time - self.last_update_time < 0.1:  # Max 10 updates per second
            return
        self.last_update_time = current_time
        
        # Store history
        self.epochs.append(epoch)
        self.losses.append(loss)
        
        # Extract parameter statistics
        weights = []
        biases = []
        gradients = []
        
        for param in model.parameters():
            if hasattr(param, 'data'):
                weights.append(param.data)
            if hasattr(param, 'grad'):
                gradients.append(abs(param.grad))
        
        self.weight_stats.append({
            'mean': np.mean(weights) if weights else 0,
            'std': np.std(weights) if weights else 0,
            'min': np.min(weights) if weights else 0,
            'max': np.max(weights) if weights else 0
        })
        
        self.grad_stats.append({
            'mean': np.mean(gradients) if gradients else 0,
            'max': np.max(gradients) if gradients else 0
        })
        
        # Update all visualizations
        self._draw_network_architecture()
        self._draw_loss_curve()
        self._draw_weight_distribution(weights)
        self._draw_gradient_magnitudes(gradients)
        self._draw_weight_statistics()
        self._draw_parameter_summary(epoch, loss, model)
        
        # Refresh display
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.01)
    
    def _draw_network_architecture(self):
        """Draw the neural network architecture."""
        self.ax_network.clear()
        self.ax_network.set_title('Network Architecture', fontweight='bold', fontsize=12)
        self.ax_network.axis('off')
        
        if not self.layers:
            return
        
        n_layers = len(self.layers)
        max_neurons = max(layer['size'] for layer in self.layers)
        
        # Layout parameters
        x_spacing = 1.0 / (n_layers + 1)
        neuron_radius = 0.02
        
        # Draw each layer
        layer_positions = []
        
        for layer_idx, layer in enumerate(self.layers):
            x = (layer_idx + 1) * x_spacing
            n_neurons = layer['size']
            
            # Limit displayed neurons for very large layers
            display_neurons = min(n_neurons, 20)
            show_ellipsis = n_neurons > display_neurons
            
            y_spacing = 0.8 / (display_neurons + 1)
            positions = []
            
            # Draw neurons
            for neuron_idx in range(display_neurons):
                y = 0.1 + (neuron_idx + 1) * y_spacing
                positions.append((x, y))
                
                # Color based on layer type
                if layer_idx == 0:
                    color = 'lightblue'
                    label = f'I{neuron_idx}'
                elif layer_idx == n_layers - 1:
                    color = 'lightcoral'
                    label = f'O{neuron_idx}'
                else:
                    color = 'lightgreen'
                    label = ''
                
                circle = patches.Circle((x, y), neuron_radius, 
                                       facecolor=color, edgecolor='black', linewidth=1.5)
                self.ax_network.add_patch(circle)
                
                # Add label for input/output
                if label:
                    self.ax_network.text(x, y, label, ha='center', va='center', 
                                       fontsize=8, fontweight='bold')
            
            # Show ellipsis if too many neurons
            if show_ellipsis:
                y_ellipsis = 0.1 + (display_neurons + 1) * y_spacing
                self.ax_network.text(x, y_ellipsis, '...', ha='center', va='center',
                                   fontsize=12, fontweight='bold')
            
            # Layer label
            if layer_idx == 0:
                layer_name = f'Input\n({n_neurons})'
            elif layer_idx == n_layers - 1:
                layer_name = f'Output\n({n_neurons})'
            else:
                layer_name = f'Hidden {layer_idx}\n({n_neurons})'
            
            self.ax_network.text(x, 0.02, layer_name, ha='center', va='top',
                               fontsize=9, fontweight='bold')
            
            layer_positions.append(positions)
        
        # Draw connections (sample only to avoid clutter)
        for layer_idx in range(len(layer_positions) - 1):
            from_positions = layer_positions[layer_idx]
            to_positions = layer_positions[layer_idx + 1]
            
            # Sample connections to avoid clutter
            max_connections = 50
            n_from = len(from_positions)
            n_to = len(to_positions)
            n_connections = n_from * n_to
            
            if n_connections <= max_connections:
                # Draw all connections
                for x1, y1 in from_positions:
                    for x2, y2 in to_positions:
                        self.ax_network.plot([x1, x2], [y1, y2], 'gray', 
                                           alpha=0.2, linewidth=0.5)
            else:
                # Draw sample connections
                for _ in range(max_connections):
                    from_idx = np.random.randint(0, n_from)
                    to_idx = np.random.randint(0, n_to)
                    x1, y1 = from_positions[from_idx]
                    x2, y2 = to_positions[to_idx]
                    self.ax_network.plot([x1, x2], [y1, y2], 'gray', 
                                       alpha=0.1, linewidth=0.3)
        
        self.ax_network.set_xlim(0, 1)
        self.ax_network.set_ylim(0, 1)
    
    def _draw_loss_curve(self):
        """Draw the training loss curve."""
        self.ax_loss.clear()
        self.ax_loss.set_title('Training Loss', fontweight='bold', fontsize=11)
        
        if len(self.losses) > 0:
            self.ax_loss.plot(list(self.epochs), list(self.losses), 
                            'b-', linewidth=2, label='Loss')
            self.ax_loss.set_xlabel('Epoch', fontsize=10)
            self.ax_loss.set_ylabel('Loss', fontsize=10)
            self.ax_loss.grid(True, alpha=0.3)
            self.ax_loss.legend(loc='upper right', fontsize=9)
            
            # Add current value annotation
            if len(self.losses) > 0:
                last_loss = self.losses[-1]
                self.ax_loss.text(0.02, 0.98, f'Current: {last_loss:.6f}',
                                transform=self.ax_loss.transAxes,
                                fontsize=9, verticalalignment='top',
                                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    def _draw_weight_distribution(self, weights):
        """Draw histogram of weight values."""
        self.ax_weights.clear()
        self.ax_weights.set_title('Weight Distribution', fontweight='bold', fontsize=11)
        
        if len(weights) > 0:
            self.ax_weights.hist(weights, bins=50, color='steelblue', 
                               alpha=0.7, edgecolor='black')
            self.ax_weights.axvline(0, color='red', linestyle='--', 
                                   linewidth=2, alpha=0.7, label='Zero')
            self.ax_weights.set_xlabel('Weight Value', fontsize=10)
            self.ax_weights.set_ylabel('Frequency', fontsize=10)
            self.ax_weights.grid(True, alpha=0.3, axis='y')
            self.ax_weights.legend(fontsize=9)
    
    def _draw_gradient_magnitudes(self, gradients):
        """Draw histogram of gradient magnitudes."""
        self.ax_grads.clear()
        self.ax_grads.set_title('Gradient Magnitudes', fontweight='bold', fontsize=11)
        
        if len(gradients) > 0:
            self.ax_grads.hist(gradients, bins=50, color='coral', 
                             alpha=0.7, edgecolor='black')
            self.ax_grads.set_xlabel('|Gradient|', fontsize=10)
            self.ax_grads.set_ylabel('Frequency', fontsize=10)
            self.ax_grads.grid(True, alpha=0.3, axis='y')
            self.ax_grads.set_yscale('log')
    
    def _draw_weight_statistics(self):
        """Draw weight statistics over time."""
        self.ax_weight_stats.clear()
        self.ax_weight_stats.set_title('Weight Statistics', fontweight='bold', fontsize=11)
        
        if len(self.weight_stats) > 0:
            epochs_list = list(self.epochs)
            means = [s['mean'] for s in self.weight_stats]
            stds = [s['std'] for s in self.weight_stats]
            
            self.ax_weight_stats.plot(epochs_list, means, 'b-', 
                                    linewidth=2, label='Mean', alpha=0.8)
            self.ax_weight_stats.plot(epochs_list, stds, 'r-', 
                                    linewidth=2, label='Std Dev', alpha=0.8)
            self.ax_weight_stats.set_xlabel('Epoch', fontsize=10)
            self.ax_weight_stats.set_ylabel('Value', fontsize=10)
            self.ax_weight_stats.grid(True, alpha=0.3)
            self.ax_weight_stats.legend(loc='upper right', fontsize=9)
    
    def _draw_parameter_summary(self, epoch, loss, model):
        """Draw parameter summary table."""
        self.ax_summary.clear()
        self.ax_summary.axis('off')
        
        # Count parameters
        n_params = len(model.parameters())
        
        weights = []
        biases = []
        gradients = []
        
        for param in model.parameters():
            if hasattr(param, 'data'):
                weights.append(param.data)
            if hasattr(param, 'grad'):
                gradients.append(abs(param.grad))
        
        # Create summary text
        summary_text = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  TRAINING SUMMARY - Epoch {epoch:>6}  │  Loss: {loss:>10.6f}                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Parameters: {n_params:>6}                                                          ║
║                                                                              ║
║  Weights:    Mean={np.mean(weights) if weights else 0:>8.4f}  Std={np.std(weights) if weights else 0:>8.4f}  Min={np.min(weights) if weights else 0:>8.4f}  Max={np.max(weights) if weights else 0:>8.4f}  ║
║  Gradients:  Mean={np.mean(gradients) if gradients else 0:>8.4f}  Max={np.max(gradients) if gradients else 0:>8.4f}                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
        """
        
        self.ax_summary.text(0.5, 0.5, summary_text, 
                           ha='center', va='center',
                           fontsize=10, fontfamily='monospace',
                           bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    def finish(self):
        """Clean up and close visualization."""
        if self.is_running:
            print("\n" + "=" * 80)
            print("  LIVE TRAINING VISUALIZATION FINISHED")
            print("=" * 80)
            print("  - Close the window or press Ctrl+C to continue")
            print("=" * 80 + "\n")
            
            self.is_running = False
            plt.ioff()
            # Keep window open for viewing
            plt.show()
    
    def close(self):
        """Force close the visualization window."""
        if self.fig:
            plt.close(self.fig)
        self.is_running = False


# Convenience function for use in training loops
def create_visualizer(model, enabled=False, update_interval=1):
    """
    Create and start a live training visualizer.
    
    Args:
        model: MLP model to visualize
        enabled: Whether visualization is enabled
        update_interval: Update every N epochs
    
    Returns:
        LiveTrainingVisualizer instance or None if disabled
    """
    if not enabled:
        return None
    
    viz = LiveTrainingVisualizer(model, update_interval=update_interval)
    viz.start()
    return viz

