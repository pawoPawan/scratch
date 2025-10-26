# Neural Network from Scratch 🧠

A complete implementation of a Multi-Layer Perceptron (MLP) neural network built from scratch in Python, with automatic differentiation, training visualization, and production-ready model deployment features.

## 🌟 Features

### Core Neural Network
- **Custom Autograd Engine**: Automatic differentiation with computational graph
- **Flexible Architecture**: Configurable layer sizes and activation functions (tanh, relu, linear)
- **Multiple Loss Functions**: MSE, MAE, Huber loss
- **Training Features**:
  - Mini-batch gradient descent
  - Data shuffling
  - Configurable learning rates
  - Real-time loss tracking

### Data Processing
- **Automatic Normalization**: Built-in z-score normalization for features and targets
- **Outlier Removal**: Statistical outlier detection and removal
- **Multiple Datasets**:
  - sklearn make_moons (2D classification/regression)
  - House price prediction (10 features, regression)

### Production-Ready Deployment
- **NormalizedModel Wrapper**: Integrated normalization handling
  - Accepts RAW inputs (no manual normalization needed)
  - Returns RAW predictions
  - Single-file deployment (model + normalizer in one JSON file)
- **Model Persistence**: Save/load models with normalization parameters
- **Clean API**: Simple `predict(raw_input) → raw_output` interface

### Visualization
- **Live Training Visualization** 🎨
  - Real-time network architecture display
  - Training loss curves
  - Weight distribution histograms
  - Gradient magnitude tracking
  - Parameter statistics
- **Prediction Visualizations**:
  - Moon curves and decision boundaries
  - House price prediction analysis (5 detailed plots)

## 📂 Project Structure

```
scratch/
├── value.py                    # Autograd engine (Value class)
├── neuron.py                   # Single neuron implementation
├── layer.py                    # Layer of neurons
├── mlp.py                      # Multi-layer perceptron
├── training.py                 # Training algorithms
├── error.py                    # Loss functions (MSE, MAE, Huber)
├── model.py                    # Model saving/loading + NormalizedModel
├── activations.py              # Activation functions
├── computationgraph.py         # Visualization of computational graphs
│
├── data.py                     # Moon dataset loading
├── data_house.py               # House price dataset + DataNormalizer
├── data_preprocessing.py       # Normalization utilities
│
├── visualization.py            # Prediction visualizations
├── live_training_viz.py        # Real-time training visualization
│
├── main.py                     # Moon dataset training demo
├── main_house.py               # House price prediction demo
│
├── NORMALIZATION_GUIDE.md      # Complete normalization guide
├── LIVE_VISUALIZATION_GUIDE.md # Visualization feature guide
└── Architecture.md             # System architecture documentation
```

## 🚀 Quick Start

### 1. Moon Dataset (2D Curves)

```bash
# Train model on moon dataset
python3 main.py
```

### 2. House Price Prediction

```bash
# Basic training
python3 main_house.py

# With custom parameters
python3 main_house.py --max-samples 1000 --epochs 100 --batch-size 32

# With live visualization (watch training in real-time!)
python3 main_house.py --visualize --epochs 50 --viz-interval 5
```

### 3. Using the Trained Model (Production)

```python
from model import NormalizedModel

# Load integrated model (one file, includes normalization)
model = NormalizedModel.load('integrated_house_model.json')

# Make predictions with RAW inputs (no normalization needed!)
house_features = [
    0,      # POSTED_BY (Owner)
    0,      # UNDER_CONSTRUCTION
    1,      # RERA
    3,      # BHK_NO (3 bedrooms)
    1,      # BHK_OR_RK
    2000,   # SQUARE_FT (raw value!)
    1,      # READY_TO_MOVE
    0,      # RESALE
    77.5,   # LONGITUDE
    12.9    # LATITUDE
]

# ✅ One-line prediction!
predicted_price = model.predict(house_features)
print(f"Predicted price: {predicted_price:.2f} lakhs")
```

## 📊 Training Results

### Moon Dataset
- Input: 2 features (x, label)
- Output: y coordinate (regression)
- Architecture: 2 → 16 → 16 → 1
- Final Loss: ~0.0001
- Training: 5000 epochs with batch size 32

### House Price Dataset
- Input: 10 features (property characteristics)
- Output: Price in lakhs (regression)
- Architecture: 10 → 32 → 16 → 1
- Initial Loss (unnormalized): 279,556 ❌
- Initial Loss (normalized): ~1-2 ✅
- Final Loss: ~0.1-0.5

## 🎓 Key Concepts Demonstrated

### 1. Automatic Differentiation
```python
from value import Value

# Forward pass
a = Value(2.0)
b = Value(3.0)
c = a * b + a ** 2  # c = 6 + 4 = 10

# Backward pass (automatic!)
c.backward()
print(a.grad)  # dc/da = 7.0
print(b.grad)  # dc/db = 2.0
```

### 2. Data Normalization (Critical!)
```python
# Before normalization: Loss = 279,556 ❌
# After normalization:  Loss = 1-2 ✅

# Automatic normalization in data_house.py
training_data, val_data, test_data, normalizer = load_house_price_dataset(
    normalize=True,  # ✅ Enable normalization
    remove_outliers_flag=True  # ✅ Remove statistical outliers
)
```

### 3. Production-Ready Deployment
```python
# Training phase: Create integrated model
integrated_model = NormalizedModel(model, normalizer)
integrated_model.save('model.json')  # ONE file!

# Production phase: Load and predict
model = NormalizedModel.load('model.json')
prediction = model.predict(raw_input)  # No normalization needed!
```

## 📈 Visualization Features

### Live Training Visualization
Watch your neural network train in real-time!

```bash
python3 main_house.py --visualize --viz-interval 5
```

**6-panel display:**
1. Network architecture diagram
2. Training loss curve
3. Weight distribution histograms
4. Gradient magnitude tracking
5. Weight statistics table
6. Parameter summary

### Prediction Visualizations
- **Moon curves**: Decision boundary and learned curves
- **House prices**: 5 detailed analysis plots
  - True vs Predicted scatter
  - Residual analysis
  - Percentage error distribution
  - Error by price range
  - Best/worst predictions

## 🔧 Architecture

### MLP Architecture
```
Input Layer → Hidden Layer(s) → Output Layer
     ↓              ↓                ↓
  [features]   [tanh/relu]      [linear]
```

### Training Flow
```
Data Loading → Normalization → Training → Save Model
     ↓              ↓              ↓           ↓
  CSV/sklearn   DataNormalizer   Batches   JSON+Norm
```

### Prediction Flow
```
Raw Input → Normalize → Model → Denormalize → Raw Output
    ↓           ↓         ↓          ↓            ↓
 [2000 sqft] [0.883]  [0.247]  [487.18 lakhs]  ✅
```

## 📚 Documentation

- **[NORMALIZATION_GUIDE.md](NORMALIZATION_GUIDE.md)**: Complete guide to data normalization
  - Why normalization is critical
  - Three approaches (manual, stored, integrated)
  - Usage examples and best practices

- **[LIVE_VISUALIZATION_GUIDE.md](LIVE_VISUALIZATION_GUIDE.md)**: Training visualization guide
  - How to enable live visualization
  - Understanding the 6-panel display
  - Command-line options

- **[Architecture.md](Architecture.md)**: System architecture documentation
  - Component breakdown
  - Data flow diagrams
  - Class relationships

## 🎯 Design Principles

1. **From Scratch**: No TensorFlow/PyTorch - built from first principles
2. **Educational**: Clear code with extensive comments
3. **Production-Ready**: NormalizedModel wrapper for deployment
4. **Modular**: Each component is independent and reusable
5. **Well-Documented**: Comprehensive guides and docstrings

## 🔑 Key Innovations

### 1. NormalizedModel Wrapper
**Problem**: Users must manually normalize inputs and denormalize outputs
**Solution**: Integrated model that handles normalization internally
```python
# Before: 5 manual steps ❌
normalized_input = normalizer.normalize(raw_input)
output = model(normalized_input)
raw_output = normalizer.denormalize(output)

# After: 1 step ✅
raw_output = integrated_model.predict(raw_input)
```

### 2. Single-File Deployment
**Problem**: Model and normalizer in separate files → version mismatch risk
**Solution**: Both saved in ONE JSON file
```json
{
  "architecture": {...},
  "parameters": [...],
  "normalization": {  // ← Included!
    "feature_means": [...],
    "feature_stds": [...],
    "target_mean": 90.53,
    "target_std": 104.08
  }
}
```

### 3. Live Training Visualization
**Problem**: Can't see what's happening during training
**Solution**: Real-time 6-panel matplotlib dashboard
- Watch weights evolve
- Monitor gradient flow
- Track loss convergence
- All without stopping training!

## 🧪 Testing

Run demos to verify everything works:

```bash
# Test moon dataset
python3 main.py

# Test house price prediction (quick)
python3 main_house.py --max-samples 500 --epochs 50

# Test with visualization
python3 main_house.py --visualize --max-samples 500 --epochs 50

# Test integrated model
python3 demo_integrated_model.py
```

## 📦 Requirements

- Python 3.7+
- numpy
- matplotlib
- scikit-learn (for dataset generation)

Install dependencies:
```bash
pip install numpy matplotlib scikit-learn
```

## 🤝 Contributing

This is an educational project demonstrating neural networks from scratch. Feel free to:
- Add new activation functions
- Implement new loss functions
- Add more datasets
- Improve visualizations
- Enhance documentation

## 📧 Contact

**Pawan Kumar**
- GitHub: [pawoPawan](https://github.com/pawoPawan)
- Email: pawanyadavvnit@gmail.com

## 🎓 Learning Resources

This project demonstrates:
- ✅ Automatic differentiation (backpropagation)
- ✅ Neural network architecture design
- ✅ Gradient descent optimization
- ✅ Mini-batch training
- ✅ Data normalization (critical!)
- ✅ Model persistence
- ✅ Production deployment patterns
- ✅ Real-time visualization
- ✅ Software engineering best practices

Perfect for understanding how neural networks work under the hood!

## 📄 License

MIT License - Feel free to use this code for learning and teaching!

---

⭐ **Star this repo if you found it helpful!**

Built with ❤️ by [Pawan Kumar](https://github.com/pawoPawan)

