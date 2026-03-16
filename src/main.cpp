#include <iostream>
#include "MnistLoader.h"
#include "NeuralNetwork.h"

int main() {
    std::cout << "Loading MNIST dataset..." << std::endl;
    
    std::string data_dir = "data/";
    
    Eigen::MatrixXd X_train, Y_train, X_test, Y_test;
    
    try {
        X_train = MnistLoader::loadImages(data_dir + "train-images.idx3-ubyte");
        Y_train = MnistLoader::loadLabels(data_dir + "train-labels.idx1-ubyte");
        X_test = MnistLoader::loadImages(data_dir + "t10k-images.idx3-ubyte");
        Y_test = MnistLoader::loadLabels(data_dir + "t10k-labels.idx1-ubyte");
    } catch (const std::exception& e) {
        std::cerr << "Error loading dataset: " << e.what() << std::endl;
        std::cerr << "Please run 'bash download_mnist.sh' to fetch the data." << std::endl;
        return 1;
    }

    std::cout << "Training data: " << X_train.cols() << " samples." << std::endl;
    std::cout << "Testing data: "  << X_test.cols() << " samples." << std::endl;

    // Architecture: 784 (input) -> 128 (hidden) -> 64 (hidden) -> 10 (output)
    std::vector<int> topology = {784, 128, 64, 10};
    
    double learning_rate = 0.1;
    NeuralNetwork nn(topology, learning_rate);

    int epochs = 1;
    int batch_size = 64; // Mini-batch stochastic gradient descent
    
    std::cout << "\nStarting training loop..." << std::endl;
    nn.train(X_train, Y_train, epochs, batch_size);
    
    std::cout << "\nEvaluating on test set..." << std::endl;
    double accuracy = nn.evaluate(X_test, Y_test);
    
    std::cout << "Test Accuracy: " << accuracy << "%" << std::endl;

    return 0;
}
