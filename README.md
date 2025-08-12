# MNIST Digit Classification with TensorFlow/Keras

This project trains a simple neural network to classify handwritten digits from the MNIST dataset.  
It uses TensorFlow and Keras for model building and Matplotlib for visualizing training progress.

## Dataset

- MNIST: 70,000 grayscale images of handwritten digits (28x28 pixels), labeled 0–9.
- 60,000 training images, 10,000 test images.

## Model Architecture

- Flatten layer (28x28 → 784)
- Dense (128 neurons, ReLU activation)
- Dense (10 neurons, Softmax activation)

## run

MNISTclassification.py

## Results

Epoch 1/5
1688/1688 [==============================] - 4s 2ms/step - loss: 0.2756 - accuracy: 0.9215 - val_loss: 0.1253 - val_accuracy: 0.9653
Epoch 2/5
1688/1688 [==============================] - 3s 2ms/step - loss: 0.1202 - accuracy: 0.9645 - val_loss: 0.1032 - val_accuracy: 0.9702
Epoch 3/5
1688/1688 [==============================] - 3s 2ms/step - loss: 0.0825 - accuracy: 0.9761 - val_loss: 0.0828 - val_accuracy: 0.9763
Epoch 4/5
1688/1688 [==============================] - 3s 2ms/step - loss: 0.0625 - accuracy: 0.9810 - val_loss: 0.0796 - val_accuracy: 0.9770
Epoch 5/5
1688/1688 [==============================] - 3s 2ms/step - loss: 0.0469 - accuracy: 0.9855 - val_loss: 0.0849 - val_accuracy: 0.9750
313/313 [==============================] - 0s 1ms/step - loss: 0.0860 - accuracy: 0.9739
Test accuracy: 0.9739

- Achieved ~97% accuracy on the test dataset after 5 epochs.


