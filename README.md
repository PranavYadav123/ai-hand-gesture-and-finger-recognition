# 🤖 AI-Based Hand Gesture and Finger Recognition System

An AI-powered real-time system that detects **hand gestures** and **counts fingers (1–5)** using **Deep Learning and Computer Vision**. The project uses **Convolutional Neural Networks (CNNs)** trained on labeled datasets and performs live predictions using a webcam.

---

## 📌 Project Overview

This project implements a real-time **hand gesture and finger recognition system** using **Artificial Intelligence (AI)** and **Machine Learning (ML)**.

The system captures live video frames from a webcam, preprocesses them using computer vision techniques, and predicts:

- **Finger count (1–5)**
- **Hand gestures** such as:
  - Fist
  - Palm
  - Thumbs Up
  - Thumbs Down
  - Index gestures
  - No Gesture

Two separate CNN-based deep learning models are trained using **supervised learning**:
1. Finger Counting Model  
2. Hand Gesture Classification Model  

---

## 🎯 Features

- Real-time hand gesture recognition
- Finger counting (1–5)
- CNN-based deep learning (not rule-based)
- Live webcam input
- Smooth and stable predictions
- Modular and extensible code structure

---

## 🧠 Tech Stack

### Programming Language
- Python 3.10

### Deep Learning & Machine Learning
- TensorFlow
- Keras
- Convolutional Neural Networks (CNN)
- Supervised Learning

### Computer Vision
- OpenCV

### Data Processing
- NumPy
- Scikit-learn

### Development Tools
- Visual Studio Code
- Python Virtual Environment (venv)

---

## 🗂️ Project Structure
ai-hand-gesture-recognition/
├── README.md
├── LICENSE
├── realtime_two_hand.py
├── train_finger_model.py
├── train_gesture_model.py


---

## 📊 Datasets Used

The models are trained using publicly available hand gesture image datasets.

### 🔹 Finger Counting Dataset
- **Name:** Hand Gesture Recognition Database  
- **Source:** Kaggle  
- **Link:** [https://www.kaggle.com/datasets/khawaritzmiabdallah/natural-finger-counting-dataset-1-5]

This dataset contains images of hands showing different finger counts captured under various conditions.

---

### 🔹 Hand Gesture Dataset
- **Name:** Hand Gesture Dataset (Multiple Gestures)  
- **Source:** Kaggle  
- **Link:** [https://www.kaggle.com/datasets/barnabaspeter/hand-gesture-dataset]

This dataset includes multiple hand gesture classes such as fist, palm, thumbs up, thumbs down, and index gestures.

> 📌 Note: Datasets are not uploaded to this repository due to size limitations.  
Users can download datasets directly from the provided links and place them in the appropriate folder structure.

---

## ⚙️ How the System Works

1. Image datasets are collected and labeled.
2. Images are resized and normalized.
3. CNN models are trained using supervised learning.
4. Trained models learn gesture-specific visual patterns.
5. Live video frames are captured using OpenCV.
6. Frames are preprocessed and passed to trained models.
7. The system predicts finger count and gesture in real time.

---

## ▶️ How to Run the Project

### Step 1: Create and activate virtual environment

Step 2: Install dependencies
pip install tensorflow opencv-python mediapipe numpy matplotlib scikit-learn

Step 3: Train the models (optional)
python train_finger_model.py
python train_gesture_model.py

Step 4: Run real-time detection
python realtime_two_hand.py

🧪 Model Details

Model Type: CNN (Image Classification)

Loss Function: Categorical Crossentropy

Optimizer: Adam

Training Type: Supervised Learning

🎓 Academic Relevance

This project demonstrates practical applications of:

Artificial Intelligence

Machine Learning

Deep Learning

Computer Vision

It is suitable for:

Final-year projects

Mini projects

AI/ML portfolios

Resume and interview demonstrations

📜 License

This project is licensed under the MIT License.

👨‍💻 Author

Pranav Yadav
Final Year B.E. Computer Engineering
India

🚀 Future Improvements

Increase dataset size for higher accuracy

Add more gesture classes

Improve multi-hand recognition

Deploy as a web or mobile application
