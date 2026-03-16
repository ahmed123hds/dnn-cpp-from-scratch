#pragma once
#include <Eigen/Dense>
#include <vector>
#include <iostream>

class NeuralNetwork {
private:
    std::vector<Eigen::MatrixXd> W; // Weights
    std::vector<Eigen::VectorXd> b; // Biases
    std::vector<int> topology;
    double learning_rate;

    // Activation functions & derivatives
    Eigen::MatrixXd relu(const Eigen::MatrixXd& Z);
    Eigen::MatrixXd relu_prime(const Eigen::MatrixXd& Z);
    Eigen::MatrixXd softmax(const Eigen::MatrixXd& Z);

public:
    NeuralNetwork(const std::vector<int>& topology, double lr);
    
    // Returns network final predictions
    Eigen::MatrixXd forward(const Eigen::MatrixXd& X);
    
    // Trains network via backpropagation and stochastic mini-batch gradient descent
    void train(const Eigen::MatrixXd& X_train, const Eigen::MatrixXd& Y_train, 
               int epochs, int batch_size);
               
    // Computes accuracy on test data
    double evaluate(const Eigen::MatrixXd& X_test, const Eigen::MatrixXd& Y_test);
};
