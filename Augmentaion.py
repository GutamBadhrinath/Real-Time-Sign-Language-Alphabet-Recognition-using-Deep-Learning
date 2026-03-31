import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import numpy as np

datagen = ImageDataGenerator(
    rotation_range=8,
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.05,
    shear_range=0.05,
    fill_mode='nearest'
)

# Load a sample image
img = load_img(r"C:\DL_Dataset _test\Preprocessed_Images\A\A_1.jpg")
x = img_to_array(img)
x = np.expand_dims(x, axis=0)

# Generate and visualize augmented images
plt.figure(figsize=(10, 5))
i = 0
for batch in datagen.flow(x, batch_size=1):
    plt.subplot(1, 5, i + 1)
    plt.imshow(batch[0] / 255.0)
    plt.axis('off')
    i += 1
    if i == 5:
        break
plt.suptitle("Examples of Augmented Images")
plt.show()
