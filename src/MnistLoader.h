#pragma once

#include <iostream>
#include <fstream>
#include <vector>
#include <Eigen/Dense>

class MnistLoader {
private:
    static int reverseInt(int i) {
        unsigned char c1, c2, c3, c4;
        c1 = i & 255;
        c2 = (i >> 8) & 255;
        c3 = (i >> 16) & 255;
        c4 = (i >> 24) & 255;
        return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
    }

public:
    static Eigen::MatrixXd loadImages(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open file: " + path);
        }

        int magic_number = 0, num_images = 0, n_rows = 0, n_cols = 0;
        file.read((char*)&magic_number, sizeof(magic_number));
        magic_number = reverseInt(magic_number);

        if (magic_number != 2051) throw std::runtime_error("Invalid MNIST image file!");

        file.read((char*)&num_images, sizeof(num_images));
        num_images = reverseInt(num_images);
        file.read((char*)&n_rows, sizeof(n_rows));
        n_rows = reverseInt(n_rows);
        file.read((char*)&n_cols, sizeof(n_cols));
        n_cols = reverseInt(n_cols);

        int image_size = n_rows * n_cols;
        // Matrix shape: (features, batch_size) - Optimized layout for Neural Nets in Eigen
        Eigen::MatrixXd dataset(image_size, num_images);

        for (int i = 0; i < num_images; ++i) {
            for (int j = 0; j < image_size; ++j) {
                unsigned char temp = 0;
                file.read((char*)&temp, sizeof(temp));
                dataset(j, i) = (double)temp / 255.0; // Normalize pixels to [0, 1]
            }
        }
        return dataset;
    }

    static Eigen::MatrixXd loadLabels(const std::string& path, int num_classes = 10) {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open file: " + path);
        }

        int magic_number = 0, num_items = 0;
        file.read((char*)&magic_number, sizeof(magic_number));
        magic_number = reverseInt(magic_number);

        if (magic_number != 2049) throw std::runtime_error("Invalid MNIST label file!");

        file.read((char*)&num_items, sizeof(num_items));
        num_items = reverseInt(num_items);

        // One-hot encoding: (classes, batch_size)
        Eigen::MatrixXd labels = Eigen::MatrixXd::Zero(num_classes, num_items);

        for (int i = 0; i < num_items; ++i) {
            unsigned char temp = 0;
            file.read((char*)&temp, sizeof(temp));
            labels((int)temp, i) = 1.0;
        }
        return labels;
    }
};
