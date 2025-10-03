import streamlit as st
import cv2
import tempfile
import subprocess
import os
from inference_realtime import speak
from tensorflow.keras.models import load_model
import numpy as np
import mediapipe as mp
from collections import deque, Counter

st.set_page_config(layout='wide')

st.title('Sign Language Translator - Demo')

model_path = st.text_input('Path to model .h5', 'checkpoints/asl_model.h5')
classes_path = st.text_input('Path to classes.txt', 'preprocessed/classes.txt')
use_tts = st.checkbox('Enable TTS')

if st.button('Run Webcam'):
    classes = [l.strip() for l in open(classes_path).read().splitlines()]
    model = load_model(model_path)
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)
    cap = cv2.VideoCapture(0)
    window = deque(maxlen=8)
    last = ''
    stframe = st.empty()
    while True:
        ret, img = cap.read()
        if not ret: break
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            # crop similar technique
            h, w, _ = img.shape
            xs = [int(l.x * w) for l in lm.landmark]
            ys = [int(l.y * h) for l in lm.landmark]
            x1, x2 = max(min(xs)-20,0), min(max(xs)+20,w)
            y1, y2 = max(min(ys)-20,0), min(max(ys)+20,h)
            crop = img[y1:y2, x1:x2]
            if crop.size != 0:
                inp = cv2.resize(crop, (128,128))
                inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype('float32')/255.0
                pred = model.predict(np.expand_dims(inp,0))
                idx = np.argmax(pred[0])
                window.append(classes[idx])
        most = Counter(window).most_common(1)[0][0] if window else ''
        cv2.putText(img, f'Pred: {most}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)
        stframe.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), channels='RGB')
        if use_tts and most and most != last and window.count(most) >= 5:
            speak(most)
            last = most
        if st.button('Stop'):
            break
    cap.release()
    cv2.destroyAllWindows()

