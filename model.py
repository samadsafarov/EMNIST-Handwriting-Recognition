import tensorflow as tf
from tensorflow.keras import layers, models
import tensorflow_datasets as tfds



def load_data():
    (ds_train,ds_val,ds_test), ds_info = tfds.load(
        "emnist/balanced",
        split = ["train[:80%]","train[80%:]","test"],
        shuffle_files = True,
        as_supervised = True,
        with_info = True,
    )
    return ds_train,ds_test,ds_val,ds_info

def normalize_img(image,label):
    image = tf.image.transpose(image)
    image = tf.cast(image, tf.float32)/255.0
    return image,label

ds_train,ds_test,ds_val,ds_info = load_data()
ds_train = ds_train.map(normalize_img).cache().shuffle(1000).batch(128).prefetch(tf.data.AUTOTUNE)
ds_val = ds_val.map(normalize_img).cache().shuffle(200).batch(128).prefetch(tf.data.AUTOTUNE)
ds_test = ds_test.map(normalize_img).cache().batch(128).prefetch(tf.data.AUTOTUNE)

data_augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.1)],
    layers.RandomZoom(0.1),
    )


model = models.Sequential([
    layers.Conv2D(32, kernel_size= 3, activation='relu',input_shape=(28,28,1)),
    data_augmentation,
    layers.BatchNormalization(),
    layers.Conv2D(64,kernel_size=3, activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=2),
    layers.Conv2D(64,kernel_size=3, activation="relu"),
    layers.BatchNormalization(),
    layers.Flatten(),
    layers.Dense(256,activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(256,activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(128,activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(64,activation="relu"),
    layers.BatchNormalization(),
    layers.Dense(47,activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics = ["accuracy"]
)

lr_reducer = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,     # Hər dəfə sürəti 2 dəfə azaldır
    patience=2,     # 2 epoch ərzində yaxşılaşma olmasa işə düşür
    min_lr=0.00001
)

model.fit(
    ds_train,
    epochs = 25,
    validation_data = ds_val,
    callbacks=[lr_reducer]
          )

test_loss, test_acc = model.evaluate(ds_test)
print(f"Test dəqiqliyi: {test_acc}")

model.save("emnist_model_v2.keras")