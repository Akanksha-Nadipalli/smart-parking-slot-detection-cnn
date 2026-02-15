import cv2

cap = cv2.VideoCapture("assets/parking_video.mp4")
ret, frame = cap.read()

cv2.imwrite("assets/frame.jpg", frame)
cap.release()

print("Frame saved as assets/frame.jpg")