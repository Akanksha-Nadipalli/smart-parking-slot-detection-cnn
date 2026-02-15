# Smart Parking Slot Detection using CNN

A deep learning–based system that detects parking slot occupancy (Empty / Occupied) in real time using CNN and OpenCV.

---

## Features

- CNN model trained using TensorFlow/Keras
- Real-time parking slot detection from video
- OpenCV-based inference and visualization
- Displays free and occupied slot count
- Model saving and loading for deployment

---

## Tech Stack

Python • TensorFlow/Keras • OpenCV • NumPy

---

## How It Works

- Parking slot regions are extracted from video frames  
- Each slot image is passed to the trained CNN model  
- The model predicts Empty or Occupied  
- Results are displayed using colored bounding boxes  

---

## Limitations

- Works only with fixed camera parking environments  
- Parking slot coordinates must be mapped manually  

---

## Future Improvements

- Automatic parking slot detection  
- Support for multiple parking lots and camera angles  
- Integration with live CCTV camera feeds  

---

## Run

Install dependencies:
```
pip install -r requirements.txt
```

Run detection:
```
python src/demo_video.py
```
