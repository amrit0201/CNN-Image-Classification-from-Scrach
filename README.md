#  Dog-Cat-Snake Image Classification (CNN)

This project demonstrates building and training a **Convolutional Neural Network (CNN)** to classify images of **Dogs, Cats, and Snakes** using **TensorFlow/Keras** in Google Colab.  

The goal was primarily for **learning purposes**, exploring hyperparameter tuning, and understanding how to build an image classification pipeline from scratch.

---

##  Dataset
- The dataset was downloaded directly from **Kaggle** using an API key.  
- The files were loaded into **Google Colab** for training.  
- Images were processed using **ImageDataGenerator** (resizing, scaling, and augmentations).

---

##  Model Architecture
The final optimized model after hyperparameter tuning:

- **Input shape**: `(224, 224, 3)`  
- **Conv2D layers**:
  - Conv2D(128, (3×3), ReLU, padding='same') → MaxPooling2D(2×2)  
  - Conv2D(128, (3×3), ReLU, padding='same') → MaxPooling2D(2×2)  
  - Conv2D(32, (3×3), ReLU, padding='same') → MaxPooling2D(2×2)  
  - Conv2D(32, (3×3), ReLU, padding='same') → MaxPooling2D(2×2)  
- **Flatten**  
- **Dense layer**: 64 units, ReLU  
- **Output layer**: `softmax` (number of classes = 3)  

---

##  Training Parameters
- **Optimizer**: RMSprop  
- **Learning Rate**: 0.001  
- **Loss Function**: sparse_categorical_crossentropy  
- **Epochs**: 150 (with EarlyStopping, patience=20)  
- **Batch Size**: (default from generator)  

---

##  Results
- **Maximum Validation Accuracy**: **82%**  
- **Final Saved Model Accuracy**: **79.5%** (weights from the epoch with the lowest validation loss were restored)  

---

##  Conclusion
- This project was done as a **learning exercise** and faced **processing constraints** due to limited compute resources.  
- While the custom CNN worked decently, **higher accuracy** can be achieved by using **pre-trained models** such as:
  - **VGG16**
  - **ResNet50**

---

##  Future Improvements
- Use **Transfer Learning** with pre-trained architectures.   
- Train on **more powerful GPUs** for faster convergence and better results.  

---

##  Note
This work is primarily for **educational purposes** to practice building CNNs from scratch, hyperparameter tuning, and deploying a trained model.
