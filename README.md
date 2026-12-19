# EmotiSense
### Real-Time Facial Emotion and Hand Gesture Recognition

EmotiSense is a computer vision project designed to recognize facial emotions and hand gestures in real time using a webcam.

The project combines MediaPipe for feature extraction with machine learning models for classification. A Streamlit interface provides an interactive way to test the system.

## Features

- Real-time face detection and emotion recognition.
- Real-time hand gesture recognition.
- Webcam integration.
- Machine learning-based classification.
- Interactive interface built with Streamlit.

## Technologies Used

- Python
- Streamlit
- OpenCV
- MediaPipe
- Scikit-learn
- NumPy
- Pandas
- Joblib

## Facial Emotion Recognition

The facial emotion recognition module uses MediaPipe Face Landmarker to extract facial landmarks and generate features for machine learning classification.

The system is designed to recognize seven emotion classes:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Hand Gesture Recognition

The hand gesture recognition module uses MediaPipe Hand Landmarker to extract 21 hand landmarks.

Each landmark contains three coordinates (x, y, z), resulting in 63 features for each detected hand.

A Logistic Regression classifier is used to recognize 11 gesture classes:

- Numbers: 1, 2, 3, 4, 5
- Call me
- Dislike
- Good job
- Power
- Stop
- You

## Project Structure

```text
EmotiSense/
│
├── app.py
├── requirements.txt
├── emotisense_model.pkl
├── emotisense_hand_model.pkl
├── face_landmarker.task
├── hand_landmarker.task
├── emotisense_features.csv
├── emotisense_hand_11_classes.csv
├── HandGestureTraining.ipynb
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/maryamparvan/EmotiSense.git
cd EmotiSense
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal to use EmotiSense.

## Machine Learning

The project uses extracted facial and hand landmark features as inputs to machine learning classifiers.

The hand gesture classification model was evaluated using classification metrics such as accuracy, precision, recall, and F1-score.

## Future Improvements

- Improve recognition accuracy.
- Add support for more gestures.
- Improve real-time performance.
- Expand the emotion recognition model.

## Author

**Maryam Parvan**

Computer Science Student | Machine Learning & Computer Vision
