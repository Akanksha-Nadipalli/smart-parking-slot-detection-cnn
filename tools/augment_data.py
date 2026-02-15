import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

augment = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.4, 1.6],
    horizontal_flip=True,
    fill_mode='nearest'
)

def augment_folder(folder):
    for img_name in os.listdir(folder):
        path = os.path.join(folder, img_name)
        img = cv2.imread(path)
        img = img.reshape((1,) + img.shape)

        i = 0
        for batch in augment.flow(img,
                                  batch_size=1,
                                  save_to_dir=folder,
                                  save_prefix='aug',
                                  save_format='jpg'):
            i += 1
            if i > 15:   # creates 15 new versions of each image
                break

augment_folder("dataset/train/empty")
augment_folder("dataset/train/occupied")
