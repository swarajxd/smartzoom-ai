import cv2

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    h, w, _ = frame.shape

    if len(faces) <= 1:
        # ZOOM IN (crop center)
        zoom_factor = 1.5
        new_w = int(w / zoom_factor)
        new_h = int(h / zoom_factor)

        x1 = (w - new_w) // 2
        y1 = (h - new_h) // 2

        cropped = frame[y1:y1+new_h, x1:x1+new_w]
        zoomed = cv2.resize(cropped, (w, h))

        display = zoomed

    else:
        # ZOOM OUT (show full frame)
        display = frame

    # Draw rectangles around faces
    for (x, y, fw, fh) in faces:
        cv2.rectangle(display, (x, y), (x+fw, y+fh), (0,255,0), 2)

    cv2.imshow("Auto Zoom Camera", display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()