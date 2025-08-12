\# MNIST Digit Classification with PyTorch



This project demonstrates how to build, train, and evaluate a simple neural network for handwritten digit classification using the MNIST dataset and PyTorch.



\## Dataset



\- MNIST: 70,000 grayscale images of handwritten digits (28x28 pixels).

\- 60,000 training samples, 10,000 test samples.



\## Model Architecture



\- Input layer: 784 neurons (flattened 28x28 images)

\- Hidden layer: 128 neurons, ReLU activation

\- Output layer: 10 neurons (digits 0–9), raw logits



\## Run



mnistImageClassification.py



\## Results



Epoch 1, Loss: 553.0703, Accuracy: 91.65%

Epoch 2, Loss: 240.1231, Accuracy: 96.25%

Epoch 3, Loss: 164.8713, Accuracy: 97.36%

Epoch 4, Loss: 122.5274, Accuracy: 97.96%

Epoch 5, Loss: 94.2537, Accuracy: 98.46%

Epoch 6, Loss: 74.1434, Accuracy: 98.79%

Epoch 7, Loss: 59.3168, Accuracy: 99.03%

Epoch 8, Loss: 47.0661, Accuracy: 99.24%

Epoch 9, Loss: 37.3119, Accuracy: 99.38%

Epoch 10, Loss: 30.9340, Accuracy: 99.54%

Epoch 11, Loss: 26.1846, Accuracy: 99.58%

Epoch 12, Loss: 23.2093, Accuracy: 99.62%

Epoch 13, Loss: 17.4211, Accuracy: 99.73%

Epoch 14, Loss: 17.5748, Accuracy: 99.70%

Epoch 15, Loss: 12.4559, Accuracy: 99.80%

Epoch 16, Loss: 15.5060, Accuracy: 99.74%

Epoch 17, Loss: 10.6419, Accuracy: 99.84%

Epoch 18, Loss: 13.5563, Accuracy: 99.75%

Epoch 19, Loss: 9.6611, Accuracy: 99.83%

Epoch 20, Loss: 11.8422, Accuracy: 99.79%



Test Accuracy: 97.71%



\- Achieved ~98% accuracy on the MNIST test set after 20 epochs.



