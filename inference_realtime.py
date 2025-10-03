## inference\_realtime.py
import argparse
import time
import numpy as np
import cv2
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque, Counter
from gtts import gTTS
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def crop_roi_from_landmarks(image, hand_landmarks):
    h, w, _ = image.shape
    xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
    ys = [int(lm.y * h) for lm in hand_landmarks.landmark]
    x1, x2 = max(min(xs) - 10, 0), min(max(xs) + 10, w)
    y1, y2 = max(min(ys) - 10, 0), min(max(ys) + 10, h)
    crop = image[y1:y2, x1:x2]
    return crop


def speak(text):
    try:
        tts = gTTS(text=text, lang='en')
        fname = 'tts_out.mp3'
        tts.save(fname)
        # play via cv2? we will use os default player if available
        if os.name == 'nt':
            os.system(f'start {fname}')
        else:
            # On linux/mac try mpg123/afplay
            if os.system(f'afplay {fname}') != 0:
                os.system(f'mpg123 {fname} >/dev/null 2>&1 &')
    except Exception as e:
        print('TTS failed:', e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--classes', default='preprocessed/classes.txt')
    p.add_argument('--use_tts', action='store_true')
    args = p.parse_args()

    classes = [l.strip() for l in open(args.classes).read().splitlines()]
    model = load_model(args.model)

    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)
    win_name = 'SignLang - Press q to quit'
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    # smoothing
    window = deque(maxlen=10)
    last_spoken = ''
    while True:
        ret, img = cap.read()
        if not ret: break
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)
        pred_text = ''
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            crop = crop_roi_from_landmarks(img, lm)
            if crop.size != 0:
                img_in = cv2.resize(crop, (128,128))
                img_in = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
                img_in = img_in.astype('float32') / 255.0
                pred = model.predict(np.expand_dims(img_in, axis=0))
                idx = np.argmax(pred[0])
                pred_text = classes[idx]
                window.append(pred_text)
            mp_drawing.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS)
        if len(window) > 0:
            most = Counter(window).most_common(1)[0][0]
        else:
            most = ''
        # display
        cv2.putText(img, f'Pred: {most}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow(win_name, img)
        # speak when stable and changed
        if args.use_tts and most and most != last_spoken and window.count(most) >= 6:
            speak(most)
            last_spoken = most
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
