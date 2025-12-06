Hand–Object Proximity Demo (Classical Computer Vision Prototype)

This proof-of-concept demonstrates real-time hand tracking using classical computer vision only (no MediaPipe, no OpenPose).
The system detects the user’s hand, tracks its position, and triggers SAFE, WARNING, or DANGER states based on how close the hand is to a virtual on-screen object.

Features

🎥 Real-time webcam feed (≥ 8 FPS on CPU)

✋ Hand tracking using HSV color segmentation + contours

📦 Virtual object drawn on the screen

📏 Distance-based proximity logic

🚨 DANGER DANGER alert when the hand reaches the boundary

🖥️ On-screen state visualization

Requirements

Python 3.8+

OpenCV

NumPy

Install dependencies:

pip install opencv-python numpy

Run the Demo
python hand_proximity_demo.py


Press ESC to exit.

How It Works

The webcam frame is converted to HSV.

A skin-color mask isolates the hand.

The largest contour → hand → centroid.

Distance to the virtual rectangle determines the state:

SAFE – far

WARNING – near

DANGER – touching the boundary

Notes

You may need to adjust the HSV skin-color range for your lighting.

Works on CPU only; no external pose-detection libraries used.
