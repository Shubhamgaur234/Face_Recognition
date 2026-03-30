import cv2
import os
import numpy as np

dataset_root = "dataset"
model_output = "face_model.yml"
face_size = (100, 100)

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_names = []   # To store person names in order
current_label = 0

print("Loading dataset...")

for person_name in os.listdir(dataset_root):
    person_path = os.path.join(dataset_root, person_name)

    if os.path.isdir(person_path):
        print(f"\nPerson: {person_name} → Label: {current_label}")
        label_names.append(person_name)

        for img_name in os.listdir(person_path):
            if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                img_path = os.path.join(person_path, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is not None:
                    img_resized = cv2.resize(img, face_size)
                    faces.append(img_resized)
                    labels.append(current_label)
                    print(f"   Loaded {img_name}")
                else:
                    print(f"   Failed to read {img_name}")

        current_label += 1

# Train model
if len(faces) > 0:
    print("\nTraining model...")
    recognizer.train(faces, np.array(labels))
    recognizer.save(model_output)
    print(f"Model saved → {model_output}")

    # save label names
    np.save("labels.npy", np.array(label_names))
    print("Names saved → labels.npy")
else:
    print("❌ No images found!")