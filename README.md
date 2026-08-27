# MNIST Neural Network from Scratch

A fully connected neural network built **from scratch using Python and NumPy** to recognize handwritten digits from the MNIST dataset.

The project demonstrates how a neural network works internally, including forward propagation, ReLU activation, Softmax, Cross-Entropy Loss, Backpropagation, weight updates, testing, and performance metrics.

No TensorFlow or PyTorch is used for the neural network implementation.

---

## Demo

This project includes a live visualization of the neural network while it is training.

The visualization shows:

- Input image
- Hidden Layer 1 with 128 neurons
- Hidden Layer 2 with 64 neurons
- Output Layer with 10 classes
- Training loss
- Training accuracy
- Hidden-layer activations
- Output probabilities
- Single test image prediction

### Video Demo

[Watch the Neural Network Visualization](demo/neural_network_visualization.mp4)

---

## Project Overview

The network is designed to classify handwritten digits from **0 to 9**.

Each MNIST image has a size of:

```text
28 × 28 pixels