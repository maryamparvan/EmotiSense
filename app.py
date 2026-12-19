import streamlit as st
from streamlit_webrtc import webrtc_streamer
import mediapipe as mp
import cv2
import av
import time
import pandas as pd
import joblib

model = joblib.load("emotisense_model.pkl")
hand_model = joblib.load("emotisense_hand_model.pkl")

VisionRunningMode = mp.tasks.vision.RunningMode
model_path = "face_landmarker.task"

hand_model_path = "hand_landmarker.task"
st.set_page_config(
    page_title="EmotiSense",
    page_icon="😊",
    layout="wide"
)

st.title("EmotiSense")
st.write("An AI-powered system for facial emotion " "and hand gesture recognition.")

st.divider()

st.header("Live Camera")

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True
)
landmarker = FaceLandmarker.create_from_options(options)

BaseOptionshand = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=hand_model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
hand_landmarker = HandLandmarker.create_from_options(hand_options)

def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")
    h, w, _ = img.shape
    
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_img)
    
    timestamp_ms = time.monotonic_ns() // 1_000_000
    
    face_result = landmarker.detect_for_video(mp_image,timestamp_ms)
    if face_result.face_landmarks:
        landmarks = face_result.face_landmarks[0]
        for point in landmarks:
            x = int(point.x * w)
            y = int(point.y * h)
            cv2.circle(img, (x, y), 2, (0, 255, 0), -1)
        if face_result.face_blendshapes:
            blendshapes = face_result.face_blendshapes[0]
            scores = {
                item.category_name: item.score
                for item in blendshapes
            }
            feature_names = model.feature_names_in_
            features = [
                scores[name] for name in feature_names
            ]
            features_df = pd.DataFrame([features], columns=feature_names)
            prediction = model.predict(features_df)[0]
            cv2.putText( img, f"Expression: {prediction}",(20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
    hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
    if hand_result.hand_landmarks:
        landmarks = hand_result.hand_landmarks[0]
        hand_features = []
        for point in landmarks:
            x = int(point.x * w)
            y = int(point.y * h)
            cv2.circle(img, (x, y), 2, (0, 0, 255), -1)
            hand_features.extend([point.x, point.y, point.z])
        feature_names = hand_model.feature_names_in_
        hand_features_df = pd.DataFrame(
            [hand_features],
            columns=feature_names
        )
        gesture_prediction = hand_model.predict(hand_features_df)[0]
        cv2.putText(img, f"Gesture: {gesture_prediction}",(20, 80),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255, 0, 0),2)
    return av.VideoFrame.from_ndarray(img, format="bgr24")

webrtc_streamer(
    key="emotisense-camera",
    video_frame_callback=video_frame_callback,
    video_html_attrs={
        "style": {
            "width": "65%",
            "margin": "0 auto"
        },
        "autoPlay": True,
        "controls": False
    }
)