import cv2
import os
import numpy as np

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
model_path = "face_model.yml"
face_size = (100, 100)
confidence_threshold = 120

face_cascade = cv2.CascadeClassifier(cascade_path)
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load model
if not os.path.exists(model_path):
    print("Train the model first!")
    exit()

recognizer.read(model_path)

# Load label names
names = np.load("labels.npy").tolist()

cap = cv2.VideoCapture(0)

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi_resized = cv2.resize(roi, face_size)

        label, confidence = recognizer.predict(roi_resized)

        if confidence < confidence_threshold:
            person_name = names[label]
            color = (0, 255, 0)
            text = f"{person_name} ({confidence:.0f})"
        else:
            color = (0, 0, 255)
            text = f"Unknown ({confidence:.0f})"

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
