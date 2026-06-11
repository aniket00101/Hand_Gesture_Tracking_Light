import cv2
import mediapipe as mp
import serial
import time

arduino = serial.Serial(port='COM14', baudrate=9600, timeout=1)
time.sleep(2)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

def detect_fingers(hand_landmarks, handedness):
    finger_tips = [8, 12, 16, 20]  
    finger_mcp  = [6, 10, 14, 18]  
    finger_states = [0, 0, 0, 0, 0] 

    thumb_tip  = hand_landmarks.landmark[4]
    thumb_ip   = hand_landmarks.landmark[3]   
    thumb_mcp  = hand_landmarks.landmark[2]   

    if handedness == "Right":
        finger_states[0] = 1 if thumb_tip.x < thumb_mcp.x else 0
    else:
        finger_states[0] = 1 if thumb_tip.x > thumb_mcp.x else 0

    for idx, (tip, mcp) in enumerate(zip(finger_tips, finger_mcp)):
        tip_y = hand_landmarks.landmark[tip].y
        mcp_y = hand_landmarks.landmark[mcp].y
        finger_states[idx + 1] = 1 if tip_y < mcp_y else 0

    return finger_states

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            handedness_label = hand_info.classification[0].label
            fingers_state = detect_fingers(hand_landmarks, handedness_label)
            arduino.write(bytes(fingers_state))
            print(f"Hand: {handedness_label} | Fingers State: {fingers_state}")
    else:
        arduino.write(bytes([0, 0, 0, 0, 0]))
        print("No hand detected – all OFF")

    cv2.imshow('Hand Tracking', image)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
arduino.close()