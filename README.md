# C++ Deep Neural Network from Scratch (via Eigen3)

![C++](https://img.shields.io/badge/C++-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white) ![Eigen](https://img.shields.io/badge/Eigen3-Deep_Math-blue?style=for-the-badge) ![Status](https://img.shields.io/badge/Status-Complete-success?style=for-the-badge)

A native C++ implementation of a Multi-Layer Perceptron (Deep Neural Network) built entirely without high-level Python Deep Learning frameworks. This repository leverages the **Eigen C++ Library** for highly optimized, CPU-vectorized linear algebra, proving a low-level systems understanding of artificial neural architectures and matrix calculus.

## Mathematical Rigor & Architecture

This implementation completely drops the autograd/computational-graph crutch provided by PyTorch/TensorFlow and manually implements the Backpropagation chain rule derivations:

1. **Analytical Forward & Backward Passes**: All transformations $Z^{[l]} = W^{[l]}A^{[l-1]} + b^{[l]}$ are explicitly computed and stored. The Backpropagation cache triggers manual partial derivatives $dW = \frac{1}{m} dZ \cdot A^T$ and $db = \frac{1}{m} \sum dZ$ across the network topology.
2. **Softmax Output & Cross-Entropy Stability**: Implements numerically stable Softmax prediction activations by subtracting the row-wise max vector, bounding the resulting exponentiations. It then derives the simplified loss gradient $dZ_L = \hat{Y} - Y_{true}$ directly bypassing computationally expensive chained Softmax/Cross-Entropy derivatives.
3. **Weight Initialization & Nonlinearities**: Utilizes **He Initialization** $\sim \mathcal{N}(0, \sqrt{\frac{2}{n_{in}}})$ specifically designed to prevent vanishing/exploding gradients specifically for intermediate Rectified Linear Unit (ReLU) activations.
4. **Custom Binary Parsing**: Implements a dedicated C++ IDX binary parser (`MnistLoader.h`) specifically designed to read raw Byte arrays from Yann LeCun's proprietary MNIST idx database format.

## Proof of Work: 93.45% Accuracy on MNIST

The model topology initializes as a highly sensitive `784 -> 128 -> 64 -> 10` dimension network and executes mini-batch Stochastic Gradient Descent natively over the 60,000 image Yann LeCun MNIST dataset.

### Execution
```bash
./download_mnist.sh
mkdir build && cd build
cmake .. && make
./dnn_mnist
```

### Verified Training Output (1 Epoch Limit)
```text
Loading MNIST dataset...
Training data: 60000 samples.
Testing data:  10000 samples.

Starting training loop...
Epoch 1/1 - Loss: 0.41429

Evaluating on test set...
Test Accuracy: 93.45%
```
*Attaining 93%+ accuracy within a single epoch demonstrates the underlying C++ pointer math and the Eigen3 dense matrix calculus correctly align with theoretical deep learning expectations.*

## Code Structure
- `CMakeLists.txt`: Build configuration pointing to auto-fetched Eigen3 headers.
- `src/MnistLoader.h`: Bare metal binary-byte reader for generic IDX dataset formats.
- `src/NeuralNetwork.cpp`: Core Math Engine. Contains exact derivatives (ReLU prime, Loss prime) and the explicit SGD looping updates.
- `src/main.cpp`: Executable orchestrating memory management, dataset loading, and metric evaluations.
