# C++ Deep Neural Network from Scratch (with Eigen)

A fully functional Deep Neural Network (Multi-Layer Perceptron) implemented entirely from scratch in C++ using the **Eigen** library for highly optimized linear algebra operations.

This implementation is intended to demonstrate a profound understanding of backpropagation, matrix calculus, and C++ memory management, circumventing high-level frameworks like PyTorch or TensorFlow.

## Features
- **Matrix-based Backpropagation**: All layer updates are fully vectorized across the batch size using Eigen.
- **He Initialization**: Proper weight initialization to prevent exploding/vanishing gradients during ReLU activations.
- **Softmax + Categorical Cross-Entropy**: Specifically derived gradients for numerical stability on the output layer.
- **Custom IDX Parser**: Includes a binary parser `MnistLoader.h` to read the raw Yann LeCun MNIST dataset.

## Project Structure
```text
DNN-CPP/
├── CMakeLists.txt        # Build config, automatically fetches Eigen3
├── download_mnist.sh     # Script to download and uncompress the MNIST idx files
├── README.md
├── src/
│   ├── main.cpp          # Entry point and training loop
│   ├── MnistLoader.h     # Binary parser for MNIST IDX files
│   ├── NeuralNetwork.h   # Network definitions and calculus declarations
│   └── NeuralNetwork.cpp # Math implementations (Forward, Backward, Loss)
```

## Running the Code

1. **Download the Dataset**
```bash
bash download_mnist.sh
```

2. **Build the Project**
```bash
mkdir build && cd build
cmake ..
make
```

3. **Train the Network**
```bash
./dnn_mnist
```

*Note: Ensure you have `cmake` and `make` installed. The CMake configuration will automatically fetch the Eigen3 library from its GitLab repository, so no manual installation of Eigen is required.*
