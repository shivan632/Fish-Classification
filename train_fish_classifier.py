import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.optimizers import Adam, Nadam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
import matplotlib.pyplot as plt
import numpy as np
import os
import datetime

class FishClassifier:
    def __init__(self, data_dir, img_size=(224, 224), batch_size=32):
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.class_names = sorted(os.listdir(data_dir))
        self.num_classes = len(self.class_names)
        self.model = None
        self.history = None
        
        # Setup data generators
        self.train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        
    def load_data(self):
        self.train_generator = self.train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training'
        )
        
        self.val_generator = self.train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation'
        )
        
    def build_cnn(self):
        self.model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 3)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(self.num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
    def build_transfer_model(self, base_model_name='EfficientNetB0'):
        base_model = EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=(*self.img_size, 3)
        )
        
        base_model.trainable = False
        
        self.model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(self.num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
    def train(self, epochs=20):
        """Training model with proper callback initialization"""
        callbacks = [
            EarlyStopping(patience=5, restore_best_weights=True),
            ModelCheckpoint(
                f"best_model_{datetime.datetime.now().strftime('%Y%m%d')}.h5",
                save_best_only=True
            ),
            ReduceLROnPlateau(factor=0.1, patience=3)
        ]
        
        self.history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            callbacks=callbacks
        )
        
    def save_model(self, path='fish_classifier.h5'):
        """Save the trained model to a file"""
        self.model.save(path)
        print(f"Model saved successfully at {path}")
        
    def evaluate(self, test_dir):
        """Evaluate the model on test data"""
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        loss, accuracy = self.model.evaluate(test_generator)
        print(f"Test Accuracy: {accuracy*100:.2f}%")
        return test_generator
        
    def plot_history(self):
        """Plot training history"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Train Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Val Accuracy')
        plt.title('Accuracy Over Epochs')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Train Loss')
        plt.plot(self.history.history['val_loss'], label='Val Loss')
        plt.title('Loss Over Epochs')
        plt.legend()
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    print("Training started...")
    
    classifier = FishClassifier(data_dir='data/train')
    classifier.load_data()
    classifier.build_cnn()  # CNN
    classifier.build_transfer_model()  # Transfer learning
    
    classifier.train(epochs=30)
    classifier.save_model('fish_classifier.h5')
    classifier.plot_history()