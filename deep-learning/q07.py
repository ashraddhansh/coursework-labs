import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# Directory structure:
# dataset/
#   rock/
#   paper/
#   scissors/

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    "dataset/",
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    "dataset/",
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

model = models.Sequential([
    layers.Input(shape=(64, 64, 3)),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(64, activation='relu'),
    layers.Dense(3, activation='softmax')   # 3 classes
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)


img, label = next(val_data)
pred = model.predict(img)

predicted_class = np.argmax(pred[0])
print("Predicted:", predicted_class)


# Accuracy plot
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])

plt.savefig("accuracy_plot_q07.png", dpi=300, bbox_inches='tight')
plt.close()   # important to free memory

# Loss plot
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'])

plt.savefig("loss_plot_q07.png", dpi=300, bbox_inches='tight')
plt.close()

# Get a batch
images, labels = next(val_data)

# Predict
predictions = model.predict(images)
pred_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(labels, axis=1)

class_names = list(val_data.class_indices.keys())

# Plot 10 images
plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(images[i])
    
    pred = class_names[pred_classes[i]]
    true = class_names[true_classes[i]]
    
    plt.title(f"T:{true}\nP:{pred}",
              color='green' if pred == true else 'red')
    plt.axis('off')

plt.tight_layout()
plt.savefig("sample_pred_q07.png", dpi=300, bbox_inches='tight')
