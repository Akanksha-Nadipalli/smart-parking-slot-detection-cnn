from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------- AUGMENTED TRAIN DATA ----------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,

    # ---- augmentation magic ----
    rotation_range=12,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.15,
    brightness_range=[0.6, 1.4],
    shear_range=8,
    horizontal_flip=True,
    fill_mode='nearest'
)

# ---------------- CLEAN VAL DATA (NO AUG) ----------------
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train = train_datagen.flow_from_directory(
    "dataset/train",
    target_size=(64,64),
    batch_size=8,
    class_mode='binary',
    subset='training'
)

val = val_datagen.flow_from_directory(
    "dataset/train",
    target_size=(64,64),
    batch_size=8,
    class_mode='binary',
    subset='validation'
)

# ---------------- MODEL ----------------
model = Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=(64,64,3)),
    MaxPooling2D(2,2),

    Conv2D(64,(3,3),activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(64,activation='relu'),
    Dense(1,activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ---------------- TRAIN LONGER ----------------
model.fit(train, epochs=12, validation_data=val)

model.save("models/parking_slot_cnn.h5")
