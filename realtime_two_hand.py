import cv2
import tensorflow as tf
import numpy as np

finger_model = tf.keras.models.load_model("finger_model.h5")
gesture_model = tf.keras.models.load_model("gesture_model.h5")

GESTURE_LABELS = [
    "fist",
    "index_left",
    "index_right",
    "no_gesture",
    "palm",
    "thumbs_down",
    "thumbs_up"
]

IMG_SIZE = 128

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Simple center ROI (works reliably)
    x1, y1 = w//4, h//4
    x2, y2 = 3*w//4, 3*h//4

    roi = frame[y1:y2, x1:x2]

    roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    roi_norm = roi_resized / 255.0
    roi_input = np.expand_dims(roi_norm, axis=0)

    finger_count = np.argmax(finger_model.predict(roi_input, verbose=0)) + 1
    gesture = GESTURE_LABELS[np.argmax(gesture_model.predict(roi_input, verbose=0))]

    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(frame, f"Fingers: {finger_count}", (30,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f"Gesture: {gesture}", (30,80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Hand Gesture ML (CNN Based)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
