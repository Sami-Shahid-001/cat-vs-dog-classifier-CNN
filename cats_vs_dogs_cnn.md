# Cats vs Dogs Image Classifier using CNN

A Deep Learning based Cats vs Dogs image classifier built with TensorFlow and Keras using Convolutional Neural Networks (CNNs). The project includes image preprocessing, normalization, model training, validation, and performance visualization.

---

## Overview

This project implements a Convolutional Neural Network (CNN) to classify images of cats and dogs using TensorFlow and Keras.

The model is trained on the popular Dogs vs Cats dataset downloaded from Kaggle. The project demonstrates the complete Deep Learning workflow including:

- Dataset downloading using Kaggle API
- Image preprocessing
- Data normalization
- Building CNN architecture
- Model training and validation
- Accuracy and loss visualization
- Binary image classification

This project is ideal for beginners learning:

- Computer Vision
- Convolutional Neural Networks (CNNs)
- TensorFlow/Keras
- Image preprocessing
- Deep Learning model training

---

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Kaggle API
- Jupyter Notebook

---

## Dataset

Dataset used: [Dogs vs Cats Dataset from Kaggle](https://www.kaggle.com/datasets/salader/dogsvcats)

The dataset contains images of cats and dogs, automatically loaded and converted into batches using:

```python
keras.utils.image_dataset_from_directory()
```

---

## Project Workflow

### 1. Download Dataset

```bash
!kaggle datasets download -d salader/dogsvcats
```

### 2. Extract Dataset

```python
import zipfile

zip_ref = zipfile.ZipFile('dogsvcats.zip', 'r')
zip_ref.extractall('content')
zip_ref.close()
```

### 3. Load Dataset

```python
train_ds = keras.utils.image_dataset_from_directory(
    directory='content/train',
    labels='inferred',
    label_mode='int',
    batch_size=32,
    image_size=(256, 256)
)
```

### 4. Image Normalization

Pixel values are normalized between 0 and 1:

```python
def process(image, label):
    image = tf.cast(image / 255., tf.float32)
    return image, label
```

Normalization helps with faster training, better convergence, and more stable gradients.

---

## CNN Architecture

The model uses multiple CNN layers for feature extraction.

### Layers Used

**Convolutional Layers (Conv2D)** — Extract image features such as edges, shapes, patterns, and textures.

```python
Conv2D(32, kernel_size=(3, 3), activation='relu')
```

**MaxPooling Layers** — Reduce image dimensions, computation, and extract dominant features.

```python
MaxPooling2D(pool_size=(2, 2))
```

**Flatten Layer** — Converts feature maps into a 1D vector before passing to Dense layers.

```python
Flatten()
```

**Dense Layers** — Used for classification.

```python
Dense(128, activation='relu')
```

**Dropout Layer** — Helps reduce overfitting.

```python
Dropout(0.1)
```

**Batch Normalization** — Improves training stability and speed.

```python
BatchNormalization()
```

---

## Model Compilation

```python
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
```

- **Optimizer:** Adam — updates weights efficiently during training.
- **Loss Function:** Binary Crossentropy — used for 2-class (cat/dog) classification.

---

## Model Training

```python
history = model.fit(
    train_ds,
    epochs=10,
    validation_data=validation_ds
)
```

- **Epoch:** One complete pass through the entire dataset.
- **Batch Size:** Number of images processed together.
- **Validation Data:** Used to evaluate model performance during training.

---

## Accuracy and Loss Visualization

Training and validation graphs are plotted using Matplotlib.

```python
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
```

- **Accuracy Graph:** Shows how model accuracy improves over epochs.
- **Loss Graph:** Shows how model error decreases during training.

---

## Features

- CNN-based image classification
- TensorFlow/Keras implementation
- Binary classification
- Image preprocessing & data normalization
- Training and validation pipeline
- Accuracy visualization
- Beginner-friendly Deep Learning project

---

## Concepts Learned

- Convolutional Neural Networks (CNNs)
- Convolution operation, feature maps, filters/kernels
- Pooling, flattening, dense layers
- Activation functions (ReLU)
- Binary classification
- Overfitting reduction (Dropout, Batch Normalization)
- Forward propagation & backpropagation
- Optimizers and loss functions

---

## Future Improvements

- Data augmentation
- Transfer learning
- Better CNN architectures
- Hyperparameter tuning
- Streamlit web app deployment
- Real-time image prediction
- Mobile deployment

---

## How to Run

### 1. Clone Repository

```bash
git clone <repository-link>
```

### 2. Install Dependencies

```bash
pip install tensorflow keras matplotlib numpy kaggle
```

### 3. Add Kaggle API Key

Place your `kaggle.json` file inside:

```
~/.kaggle/
```

### 4. Run Notebook

```bash
jupyter notebook
```

Then run all cells.

---

## Results

The CNN model successfully learns to distinguish between cats and dogs using image features extracted through convolutional layers, demonstrating a practical implementation of Computer Vision using Deep Learning.

---

## Author

**Samiullah Shahid**  
FAST National University  
Machine Learning & Deep Learning Enthusiast

---

## License

This project is for educational and learning purposes.
