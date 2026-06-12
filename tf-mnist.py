import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load data and scale pixels to be between 0.0 and 1.0
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# TODO: test

# 2. Build a simple sequential neural network
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),    # Turns 28x28 grid into a 784 line of pixels
    layers.Dense(128, activation='relu'),     # Brain layer with 128 nodes finding patterns
    layers.Dropout(0.2),                     # Randomly switches off 20% of nodes to prevent cheating/memorization
    layers.Dense(10, activation='softmax')   # Output layer: gives 10 probabilities (one for each digit 0-9)
])

# 3. Compile the model with settings
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. Train the model for 5 rounds (epochs)
print("--- Training Started ---")
model.fit(x_train, y_train, epochs=5)

# 5. Evaluate how well it performs on unseen test data
print("\n--- Testing Performance ---")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")