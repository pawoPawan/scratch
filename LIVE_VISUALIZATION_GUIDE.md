# Live Training Visualization Guide

## 🎨 Overview

The live training visualization feature provides real-time insights into your neural network training process. Watch as your model learns, see weights and gradients update, and understand how the network evolves during training.

## 🚀 Quick Start

### Basic Usage (No Visualization)
```bash
python3 main_house.py
```

### Enable Live Visualization
```bash
python3 main_house.py --visualize
```

### Custom Configuration
```bash
# Update visualization every 5 epochs (faster training)
python3 main_house.py --visualize --viz-interval 5

# Train for 200 epochs with visualization
python3 main_house.py --visualize --epochs 200

# Use full dataset (slower but more accurate)
python3 main_house.py --visualize --max-samples 0 --epochs 50
```

## 📊 What You'll See

The visualization window contains **6 interactive panels**:

### 1. Network Architecture (Top Left)
- **Visual representation** of your neural network
- **Layers**: Input (blue), Hidden (green), Output (red)
- **Connections**: Shows how neurons are connected
- **Real-time**: Updates as training progresses

### 2. Training Loss (Top Center)
- **Loss curve** over time
- Shows how quickly the model is learning
- Lower is better!

### 3. Weight Distribution (Top Right)
- **Histogram** of all weight values
- Should center around zero initially
- Watch how distribution evolves during training

### 4. Gradient Magnitudes (Middle Left)
- **Gradient values** for all parameters
- Helps identify:
  - **Vanishing gradients** (too small, model not learning)
  - **Exploding gradients** (too large, unstable training)
- Uses log scale for better visibility

### 5. Weight Statistics (Middle Right)
- **Mean and Standard Deviation** of weights over time
- Tracks parameter evolution
- Helps understand training dynamics

### 6. Parameter Summary (Bottom)
- **Real-time statistics** in a nice table format:
  - Current epoch and loss
  - Weight statistics (mean, std, min, max)
  - Gradient statistics (mean, max)

## 🎯 Command-Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--visualize` | Disabled | Enable live visualization |
| `--viz-interval N` | 1 | Update visualization every N epochs |
| `--epochs N` | 100 | Number of training epochs |
| `--batch-size N` | 32 | Mini-batch size for training |
| `--max-samples N` | 1000 | Max samples to load (0=all) |

## 💡 Tips for Best Results

### Performance Optimization
```bash
# Fast training with visualization (good for testing)
python3 main_house.py --visualize --viz-interval 5 --max-samples 500

# Slow, detailed view (good for understanding)
python3 main_house.py --visualize --viz-interval 1 --max-samples 200 --epochs 50
```

### Understanding the Visuals

**Good Training Signs:**
- ✅ Loss curve steadily decreasing
- ✅ Gradients neither too small (<1e-10) nor too large (>1e2)
- ✅ Weight distribution remains reasonable (not all zeros or very large)

**Warning Signs:**
- ⚠️ Loss curve plateaus early (may need more training or better learning rate)
- ⚠️ Gradients vanishing (close to zero) → Try different activation or learning rate
- ⚠️ Gradients exploding (very large) → Reduce learning rate
- ⚠️ Weights become very large → May need regularization

## 🔧 Technical Details

### How It Works
1. **Before training**: Creates visualization window with network architecture
2. **During training**: Updates every N epochs with current state
3. **After training**: Window stays open for final inspection

### Performance Impact
- **Minimal**: Visualization updates are throttled
- **Configurable**: Use `--viz-interval` to reduce frequency
- **Skippable**: Press Ctrl+C to skip updates (training continues)

## 📝 Example Workflows

### Workflow 1: Quick Model Check
```bash
# Fast iteration with small dataset
python3 main_house.py --visualize --max-samples 500 --epochs 50 --viz-interval 2
```
**Use when**: Testing model architecture, debugging

### Workflow 2: Full Training Run
```bash
# Complete training without visualization (faster)
python3 main_house.py --max-samples 0 --epochs 200
```
**Use when**: Final model training for production

### Workflow 3: Deep Analysis
```bash
# Detailed view with all updates
python3 main_house.py --visualize --viz-interval 1 --max-samples 1000 --epochs 100
```
**Use when**: Understanding training dynamics, debugging convergence issues

## 🎓 Educational Use

Perfect for:
- **Learning** how neural networks train
- **Understanding** gradient descent
- **Visualizing** backpropagation effects
- **Debugging** training issues
- **Teaching** machine learning concepts

## 🐛 Troubleshooting

### Window Doesn't Appear
- **Mac**: May need to allow terminal/Python to show windows
- **Solution**: Check System Preferences → Security & Privacy

### Visualization Too Slow
- **Increase** `--viz-interval` (e.g., 5 or 10)
- **Reduce** `--max-samples` for faster epochs

### Training Hangs
- **Close** visualization window manually
- **Or** use Ctrl+C (training will stop)

### Too Many Neurons to Display
- Network architecture shows max 20 neurons per layer
- Uses "..." to indicate more neurons
- Connections are sampled to avoid clutter

## 🔗 Related Files

- `live_training_viz.py`: Visualization implementation
- `main_house.py`: Main training script with CLI
- `training.py`: Core training loop with visualizer support
- `visualization.py`: Post-training visualizations

---

**Enjoy watching your neural network learn in real-time! 🧠✨**

