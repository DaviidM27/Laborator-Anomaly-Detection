import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers

(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

noise_factor = 0.35
x_train_noisy = x_train + noise_factor * tf.random.normal(shape=x_train.shape)
x_train_noisy = tf.clip_by_value(x_train_noisy, clip_value_min=0.0, clip_value_max=1.0).numpy()

x_test_noisy = x_test + noise_factor * tf.random.normal(shape=x_test.shape)
x_test_noisy = tf.clip_by_value(x_test_noisy, clip_value_min=0.0, clip_value_max=1.0).numpy()

class ConvAutoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            layers.Conv2D(8, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2D(4, (3, 3), activation='relu', strides=2, padding='same')
        ])
        self.decoder = keras.Sequential([
            layers.Conv2DTranspose(4, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2DTranspose(8, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')
        ])

    def call(self, inputs):
        encoded = self.encoder(inputs)
        decoded = self.decoder(encoded)
        return decoded

def plot_mnist_grid(orig, noisy, rec_orig, rec_noisy, title):
    n = 5
    plt.figure(figsize=(12, 9))
    plt.suptitle(title, fontsize=14)
    rows = [orig, noisy, rec_orig, rec_noisy]
    row_titles = ["Original", "Noisy", "Reconstructed (Original)", "Reconstructed (Noisy)"]

    for r in range(4):
        for c in range(n):
            ax = plt.subplot(4, n, r * n + c + 1)
            plt.imshow(rows[r][c].squeeze(), cmap='gray')
            plt.axis('off')
            if c == 0:
                ax.set_title(row_titles[r], loc='left', fontsize=10)
    plt.tight_layout()
    plt.show()

cae = ConvAutoencoder()
cae.compile(optimizer='adam', loss='mse')

cae.fit(
    x_train,
    x_train,
    epochs=10,
    batch_size=64,
    validation_data=(x_test, x_test),
    verbose=1
)

train_rec = cae.predict(x_train)
train_loss = np.mean(np.square(x_train - train_rec), axis=(1, 2, 3))
threshold = np.mean(train_loss) + np.std(train_loss)

test_rec_orig = cae.predict(x_test)
test_loss_orig = np.mean(np.square(x_test - test_rec_orig), axis=(1, 2, 3))
acc_orig = np.mean(test_loss_orig <= threshold)

test_rec_noisy = cae.predict(x_test_noisy)
test_loss_noisy = np.mean(np.square(x_test_noisy - test_rec_noisy), axis=(1, 2, 3))
acc_noisy = np.mean(test_loss_noisy > threshold)

print(f"Standard CAE -> Original Test Accuracy: {acc_orig:.4f} | Noisy Test Accuracy: {acc_noisy:.4f}")

plot_mnist_grid(x_test[:5], x_test_noisy[:5], test_rec_orig[:5], test_rec_noisy[:5], "Convolutional Autoencoder")

dae = ConvAutoencoder()
dae.compile(optimizer='adam', loss='mse')

dae.fit(
    x_train_noisy,
    x_train,
    epochs=10,
    batch_size=64,
    validation_data=(x_test_noisy, x_test),
    verbose=1
)

dae_rec_orig = dae.predict(x_test)
dae_rec_noisy = dae.predict(x_test_noisy)

plot_mnist_grid(x_test[:5], x_test_noisy[:5], dae_rec_orig[:5], dae_rec_noisy[:5], "Denoising Convolutional Autoencoder")