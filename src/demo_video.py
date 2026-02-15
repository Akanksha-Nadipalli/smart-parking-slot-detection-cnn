import cv2
import numpy as np
from tensorflow.keras.models import load_model
from slots_video import slots

# -------- Load trained CNN model --------
model = load_model("models/parking_slot_cnn.h5",compile=False)

# -------- Predict function --------
def predict_slots(frame):
    crops = []

    for (x1, y1, x2, y2) in slots:
        crop = frame[y1:y2, x1:x2]
        crop = cv2.resize(crop, (64, 64))
        crop = crop / 255.0
        crops.append(crop)

    crops = np.array(crops)
    preds = model.predict(crops, verbose=0)
    return preds


# -------- Open video --------
cap = cv2.VideoCapture("assets/parking_video.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    preds = predict_slots(frame)

    free = 0
    occupied = 0
    output = frame.copy()

    for i, (x1, y1, x2, y2) in enumerate(slots):
        prob = preds[i][0]

        if prob > 0.5:
            color = (0, 0, 255)  # red
            occupied += 1
        else:
            color = (0, 255, 0)  # green
            free += 1

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

    cv2.putText(output, f"Free: {free}  Occupied: {occupied}",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Smart Parking Detection", output)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
