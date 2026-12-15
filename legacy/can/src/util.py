import os

import numpy as np
from PIL import Image
from tqdm import tqdm

# Utilities for the Creative-GAN


def inverse_norm_image(image):
    image = (np.array(image) - 1.0) * 127.5
    return image.astype("uint8")


def norm_image(image):
    return (np.array(image) / 127.5) - 1.0


def save_image(image, name, counter):
    image = np.asarray(image).reshape(128, 128, 3)
    image = Image.fromarray(inverse_norm_image(image))
    image.save(f"fake_art/{name}{counter}.jpg", "JPEG")


def resize_image(url, size):
    training_data = []
    for file in os.listdir(url):
        image = Image.open(url + file)
        image = image.resize(size)
        training_data.append(norm_image(np.asarray(image)))
    return training_data


def shuffle_data(training_data):
    np.random.shuffle(training_data)
    return training_data


def load_data_art():
    training_data = resize_image("new_data/", (128, 128))
    return np.asarray(training_data)
