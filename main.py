import cv2
import numpy as np
import time
OBJ_X1, OBJ_Y1 = 300, 150
OBJ_X2, OBJ_Y2 = 380, 230
SAFE_DIST = 150
WARN_DIST = 80
DANGER_DIST = 40
# -----------------------------
def point_to_rect_distance(px, py, x1, y1, x2, y2):
    cx = np.clip(px, x1, x2)
    cy = np.clip(py, y1, y2)
    return np.sqrt((px - cx) ** 2 + (py - cy) ** 2)

# -----------------------------
def segment_hand(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 20, 70], dtype=np.uint8)
    upper = np.array([25, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    mask = cv2.erode(mask, None, iterations=1)
    mask = cv2.dilate(mask, None, iterations=2)
    return mask
# -----------------------------
cap = cv2.VideoCapture(0)
prev_time = time.time()
fps = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    mask = segment_hand(frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hand_centroid = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area > 3000:  
            M = cv2.moments(largest)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                hand_centroid = (cx, cy)
                cv2.drawContours(frame, [largest], -1, (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 7, (0, 0, 255), -1)
    cv2.rectangle(frame, (OBJ_X1, OBJ_Y1), (OBJ_X2, OBJ_Y2), (255, 255, 0), 2)
    cv2.putText(frame, "VIRTUAL OBJECT", (OBJ_X1 - 40, OBJ_Y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    state = "NO HAND DETECTED"
    color = (255, 255, 255)
    if hand_centroid:
        px, py = hand_centroid
        dist = point_to_rect_distance(px, py, OBJ_X1, OBJ_Y1, OBJ_X2, OBJ_Y2)
        if dist > SAFE_DIST:
            state = "SAFE"
            color = (0, 255, 0)
        elif dist > WARN_DIST:
            state = "WARNING"
            color = (0, 255, 255)
        else:
            state = "DANGER"
            color = (0, 0, 255)
            cv2.putText(frame, "DANGER  DANGER", (w//2 - 130, 50),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 3)
        cv2.line(frame, (px, py),
                 (np.clip(px, OBJ_X1, OBJ_X2), np.clip(py, OBJ_Y1, OBJ_Y2)),
                 color, 2)
    cv2.putText(frame, f"STATE: {state}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    now = time.time()
    fps = 0.95 * fps + 0.05 * (1 / (now - prev_time))
    prev_time = now
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("Hand Boundary Interaction Demo", frame)
    cv2.imshow("Hand Mask", mask)
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()