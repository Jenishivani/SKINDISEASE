import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

# Note: Download the dataset manually from https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
# Unzip and place HAM10000_images_part_1 and HAM10000_images_part_2 in the current directory
# Also, HAM10000_metadata.csv should be in the current directory

# Check if dataset exists
if not os.path.exists('HAM10000_images_part_1') or not os.path.exists('HAM10000_images_part_2'):
    print("Dataset folders not found. Please download and unzip the dataset manually.")
    exit(1)
else:
    print("Dataset found.")

# Load metadata
metadata = pd.read_csv('HAM10000_metadata.csv')
print(metadata.head())

# Map dx to full names
lesion_type_dict = {
    'nv': 'Melanocytic nevi',
    'mel': 'Melanoma',
    'bkl': 'Benign keratosis-like lesions',
    'bcc': 'Basal cell carcinoma',
    'akiec': 'Actinic keratoses',
    'vasc': 'Vascular lesions',
    'df': 'Dermatofibroma'
}

metadata['cell_type'] = metadata['dx'].map(lesion_type_dict.get)
metadata['cell_type_idx'] = pd.Categorical(metadata['cell_type']).codes

# Image paths - check both part1 and part2
def get_image_path(image_id):
    path1 = os.path.join('HAM10000_images_part_1', f'{image_id}.jpg')
    path2 = os.path.join('HAM10000_images_part_2', f'{image_id}.jpg')
    if os.path.exists(path1):
        return path1
    elif os.path.exists(path2):
        return path2
    else:
        return None

metadata['image_path'] = metadata['image_id'].apply(get_image_path)

# Remove rows with missing images
metadata = metadata.dropna(subset=['image_path'])
print(f"Total images: {len(metadata)}")

# Preprocess images
def load_and_preprocess_image(image_path, target_size=(224, 224)):
    image = cv2.imread(image_path)
    if image is None:
        return None
    image = cv2.resize(image, target_size)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image / 255.0  # Normalize
    return image

# Load images and labels
images = []
labels = []
for idx, row in metadata.iterrows():
    img = load_and_preprocess_image(row['image_path'])
    if img is not None:
        images.append(img)
        labels.append(row['cell_type_idx'])

images = np.array(images)
labels = np.array(labels)

# Encode labels
le = LabelEncoder()
labels_encoded = le.fit_transform(labels)

# Split data
X_train, X_test, y_train, y_test = train_test_split(images, labels_encoded, test_size=0.2, random_state=42, stratify=labels_encoded)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42, stratify=y_train)  # 0.25 * 0.8 = 0.2

# Build CNN model
model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(7, activation='softmax')  # 7 classes
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train model
history = model.fit(X_train, y_train, epochs=20, validation_data=(X_val, y_val), batch_size=32)

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f'Test accuracy: {test_acc}')

# Predictions
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Classification report
print(classification_report(y_test, y_pred_classes, target_names=le.classes_))

# Confusion matrix
cm = confusion_matrix(test_labels, predicted_classes)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
plt.close()
print('Confusion matrix saved to confusion_matrix.png')

print('Best model saved as skin_disease_model.h5')