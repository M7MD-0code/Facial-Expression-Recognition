## Mohamed Ahmed Mohamed Ahmed

# Facial Expression Recognition

A CNN that detects faces and classifies five expressions: **angry, happy, neutral, sad and surprise**. It comes with a Streamlit app for image uploads and camera photos.

## Features
- Face detection with OpenCV Haar cascades
- Custom CNN built with TensorFlow/Keras
- Predictions from an uploaded image or the camera

## Dataset
[FER2013](https://www.kaggle.com/datasets/msambare/fer2013), limited to five classes (disgust and fear excluded).

## Results
Test set of 6,043 images: **75% accuracy**, **0.74 macro F1**.

| Expression | Precision | Recall | F1-score |
|---|---|---|---|
| Angry | 0.70 | 0.67 | 0.69 |
| Happy | 0.91 | 0.85 | 0.88 |
| Neutral | 0.64 | 0.69 | 0.66 |
| Sad | 0.65 | 0.63 | 0.64 |
| Surprise | 0.79 | 0.88 | 0.83 |

## Project Structure
```
├── app.py                                        # Streamlit app
├── emotion_model.keras                           # trained model
├── facial_expression_recognition_5classes.ipynb  # training and evaluation
└── requirements.txt
```

## Limitations
- Face detection works best on well-lit, front-facing faces.
- Every detected face is assigned one of the five classes.
- Predictions describe visible expressions and are not definitive evidence of a person's actual emotional state.
- 
## Run Locally
- pip install -r requirements.txt
- Run the application:
- streamlit run app.py
