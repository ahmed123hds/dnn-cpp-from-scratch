#include "NeuralNetwork.h"
#include <cmath>

NeuralNetwork::NeuralNetwork(const std::vector<int>& topology, double lr) 
    : topology(topology), learning_rate(lr) {
    
    for (size_t i = 1; i < topology.size(); i++) {
        int in_features = topology[i-1];
        int out_features = topology[i];
        
        // He Initialization (ideal for ReLU activations to prevent vanishing gradients)
        Eigen::MatrixXd weight = Eigen::MatrixXd::Random(out_features, in_features) * std::sqrt(2.0 / in_features);
        Eigen::VectorXd bias = Eigen::VectorXd::Zero(out_features);
        
        W.push_back(weight);
        b.push_back(bias);
    }
}

Eigen::MatrixXd NeuralNetwork::relu(const Eigen::MatrixXd& Z) {
    return Z.cwiseMax(0.0);
}

Eigen::MatrixXd NeuralNetwork::relu_prime(const Eigen::MatrixXd& Z) {
    return (Z.array() > 0.0).cast<double>();
}

Eigen::MatrixXd NeuralNetwork::softmax(const Eigen::MatrixXd& Z) {
    // For numerical stability: subtract the column maximum from each element
    Eigen::RowVectorXd max_vals = Z.colwise().maxCoeff();
    Eigen::MatrixXd shifted_Z = Z.rowwise() - max_vals;
    Eigen::MatrixXd exp_Z = shifted_Z.array().exp();
    Eigen::RowVectorXd sum_exp = exp_Z.colwise().sum();
    return exp_Z.array().rowwise() / sum_exp.array();
}

Eigen::MatrixXd NeuralNetwork::forward(const Eigen::MatrixXd& X) {
    Eigen::MatrixXd A = X;
    for (size_t i = 0; i < W.size(); i++) {
        Eigen::MatrixXd Z = W[i] * A;
        Z.colwise() += b[i]; // Broadcast bias addition to each batch example
        
        if (i == W.size() - 1) {
            A = softmax(Z); // Output layer activation
        } else {
            A = relu(Z);    // Hidden layer activation
        }
    }
    return A;
}

void NeuralNetwork::train(const Eigen::MatrixXd& X_train, const Eigen::MatrixXd& Y_train, 
                          int epochs, int batch_size) {
    
    int num_samples = X_train.cols();
    
    for (int epoch = 0; epoch < epochs; epoch++) {
        double total_loss = 0.0;
        
        for (int i = 0; i < num_samples; i += batch_size) {
            int current_batch_size = std::min(batch_size, num_samples - i);
            
            // Extract mini-batch
            Eigen::MatrixXd X_batch = X_train.middleCols(i, current_batch_size);
            Eigen::MatrixXd Y_batch = Y_train.middleCols(i, current_batch_size);
            
            // Forward pass (storing intermediate values for backprop)
            std::vector<Eigen::MatrixXd> A;
            std::vector<Eigen::MatrixXd> Z;
            
            A.push_back(X_batch);
            for (size_t l = 0; l < W.size(); l++) {
                Eigen::MatrixXd z = W[l] * A.back();
                z.colwise() += b[l];
                Z.push_back(z);
                
                if (l == W.size() - 1) {
                    A.push_back(softmax(z));
                } else {
                    A.push_back(relu(z));
                }
            }
            
            // Backpropagation Calculus
            std::vector<Eigen::MatrixXd> dW(W.size());
            std::vector<Eigen::VectorXd> db(b.size());
            
            // Output layer error (Cross entropy + Softmax derivative simplifies to A - Y)
            Eigen::MatrixXd dZ = A.back() - Y_batch;
            
            for (int l = W.size() - 1; l >= 0; l--) {
                dW[l] = (dZ * A[l].transpose()) / current_batch_size;
                db[l] = dZ.rowwise().mean(); // Sum over batch, divided by batch size
                
                if (l > 0) {
                    // Propagate error backward to the previous layer
                    Eigen::MatrixXd dA = W[l].transpose() * dZ;
                    dZ = dA.cwiseProduct(relu_prime(Z[l-1]));
                }
            }
            
            // Optimization step (SGD)
            for (size_t l = 0; l < W.size(); l++) {
                W[l] -= learning_rate * dW[l];
                b[l] -= learning_rate * db[l];
            }
            
            // Loss Tracking
            Eigen::MatrixXd A_out = A.back();
            Eigen::MatrixXd log_A = (A_out.array() + 1e-9).log(); // epsilon to prevent log(0)
            double loss = -(Y_batch.cwiseProduct(log_A)).sum() / current_batch_size;
            total_loss += loss;
        }
        
        std::cout << "Epoch " << epoch + 1 << "/" << epochs 
                  << " - Loss: " << total_loss / (num_samples / batch_size) << std::endl;
    }
}

double NeuralNetwork::evaluate(const Eigen::MatrixXd& X_test, const Eigen::MatrixXd& Y_test) {
    Eigen::MatrixXd predictions = forward(X_test);
    
    int correct = 0;
    int total = X_test.cols();
    
    for (int i = 0; i < total; i++) {
        int pred_class, true_class;
        predictions.col(i).maxCoeff(&pred_class);
        Y_test.col(i).maxCoeff(&true_class);
        
        if (pred_class == true_class) {
            correct++;
        }
    }
    
    return (double)correct / total * 100.0;
}
