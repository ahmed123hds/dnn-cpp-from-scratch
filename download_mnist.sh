#!/bin/bash
mkdir -p data
cd data
echo "Downloading MNIST dataset..."
wget -qO- https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz | gunzip > train-images.idx3-ubyte
wget -qO- https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz | gunzip > train-labels.idx1-ubyte
wget -qO- https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz | gunzip > t10k-images.idx3-ubyte
wget -qO- https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz | gunzip > t10k-labels.idx1-ubyte
echo "Downloaded and extracted successfully!"
