import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import joblib
import math
import ctypes

model = joblib.load("model.pkl")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

screen_w = ctypes.windll.user32.GetSystemMetrics(0)
screen_h = ctypes.windll.user32.GetSystemMetrics(1)

SMOOTHING = 0.2
buffer_x = deque(maxlen=5)
buffer_y = deque(maxlen=5)
prev_x, prev_y = 0, 0

MARGIN = 0.1  

volume_anchor_x = None

def dist(a, b):
    return math.dist((a.x, a.y), (b.x, b.y))

def lerp(prev, new, f):
    return prev + (new - prev) * f

def move_mouse(x, y):
    ctypes.windll.user32.SetCursorPos(int(x), int(y))

def click_left():
    ctypes.windll.user32.mouse_event(2,0,0,0,0)  # down
    ctypes.windll.user32.mouse_event(4,0,0,0,0)  # up

def click_right():
    ctypes.windll.user32.mouse_event(8,0,0,0,0)  # right down
    ctypes.windll.user32.mouse_event(16,0,0,0,0) # right up

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    right_hand, right_gesture = None, None
    left_hand, left_gesture = None, None

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_label = handedness.classification[0].label
            points = [coord for lm in hand_landmarks.landmark for coord in (lm.x, lm.y, lm.z)]
            gesture = model.predict([points])[0]

            if hand_label == "Right":
                right_hand = hand_landmarks
                right_gesture = gesture
            else:
                left_hand = hand_landmarks
                left_gesture = gesture

    if right_hand and right_gesture == "MOUSE":
        idx = right_hand.landmark[8]
        x_cam, y_cam = idx.x, idx.y

        x_cam = np.clip(x_cam, MARGIN, 1 - MARGIN)
        y_cam = np.clip(y_cam, MARGIN, 1 - MARGIN)

        target_x = np.interp(x_cam, [MARGIN, 1 - MARGIN], [0, screen_w])
        target_y = np.interp(y_cam, [MARGIN, 1 - MARGIN], [0, screen_h])

        buffer_x.append(target_x)
        buffer_y.append(target_y)
        median_x, median_y = np.median(buffer_x), np.median(buffer_y)
        curr_x = lerp(prev_x, median_x, SMOOTHING)
        curr_y = lerp(prev_y, median_y, SMOOTHING)
        prev_x, prev_y = curr_x, curr_y

        move_mouse(curr_x, curr_y)

        if dist(right_hand.landmark[4], idx) < 0.03:
            click_left()

        if dist(right_hand.landmark[4], right_hand.landmark[12]) < 0.03:
            click_right()

    if left_hand and left_gesture == "VOLUME":
        idx = left_hand.landmark[8]
        if volume_anchor_x is None:
            volume_anchor_x = idx.x
        dx = idx.x - volume_anchor_x
        sensitivity = 0.015
        if dx > sensitivity:
            ctypes.windll.user32.keybd_event(0xAF,0,0,0)  # Volume Up
            ctypes.windll.user32.keybd_event(0xAF,0,2,0)
            volume_anchor_x = idx.x
        elif dx < -sensitivity:
            ctypes.windll.user32.keybd_event(0xAE,0,0,0)  # Volume Down
            ctypes.windll.user32.keybd_event(0xAE,0,2,0)
            volume_anchor_x = idx.x
        cv2.putText(frame, "MODE: VOLUME", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,200,0), 2)

    if right_gesture:
        cv2.putText(frame, f"Right: {right_gesture}", (20,120), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    if left_gesture:
        cv2.putText(frame, f"Left: {left_gesture}", (20,160), cv2.FONT_HERSHEY_SIMPLEX,1,(255,200,0),2)

    cv2.imshow("Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
