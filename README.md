# Face Detection with Haar Cascades

## Aim

To implement face detection and eye detection in static images using OpenCV and Haar Cascade Classifiers.

## Software Required

- Anaconda – Python 3.9 or above
- OpenCV
- NumPy
- Matplotlib
- Jupyter Notebook

## Algorithm

### I) Import Libraries and Load Images

- Step 1: Import NumPy, OpenCV and Matplotlib.
- Step 2: Read the input images in grayscale using `cv2.imread()`.
- Step 3: Display the images using Matplotlib.

### II) Load Face Cascade Classifier

- Step 1: Load the Haar Cascade XML file for frontal face detection.
- Step 2: Initialize the face cascade classifier.

### III) Perform Face Detection

- Step 1: Define the `detect_face()` function.
- Step 2: Copy the input image.
- Step 3: Detect faces using `detectMultiScale()`.
- Step 4: Draw rectangles around detected faces.
- Step 5: Display the output images.

### IV) Perform Adjusted Face Detection

- Step 1: Define the `adj_detect_face()` function.
- Step 2: Use `scaleFactor=1.2` and `minNeighbors=5`.
- Step 3: Draw rectangles around detected faces.
- Step 4: Display the result.

### V) Perform Eye Detection

- Step 1: Load the Haar Cascade XML file for eye detection.
- Step 2: Define the `detect_eyes()` function.
- Step 3: Detect eyes using `detectMultiScale()`.
- Step 4: Draw rectangles around detected eyes.
- Step 5: Display the final images.

## Program
### Developed by

#### Name: Madhumitha R R

#### Reg No: 212224420083


```python
import numpy as np
import cv2
import matplotlib.pyplot as plt
%matplotlib inline

with_out_glass = cv2.imread("without glass.png", 0)
with_glass = cv2.imread("with glass.png", 0)
group_photo = cv2.imread("group.png", 0)

plt.imshow(with_glass, cmap='gray')

plt.imshow(with_out_glass, cmap='gray')

plt.imshow(group_photo, cmap='gray')

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def detect_face(img):
    face_img = img.copy()
    face_rects = face_cascade.detectMultiScale(face_img)

    for (x,y,w,h) in face_rects:
        cv2.rectangle(face_img, (x,y), (x+w,y+h), (255,0,0), 2)

    return face_img

result = detect_face(with_glass)
plt.imshow(result, cmap='gray')

result = detect_face(with_out_glass)
plt.imshow(result, cmap='gray')

result = detect_face(group_photo)
plt.imshow(result, cmap='gray')

def adj_detect_face(img):

    face_img = img.copy()

    face_rects = face_cascade.detectMultiScale(
        face_img, scaleFactor=1.2, minNeighbors=5
    )

    for (x,y,w,h) in face_rects:
        cv2.rectangle(face_img, (x,y), (x+w,y+h), (255,255,255), 2)

    return face_img

result = adj_detect_face(group_photo)
plt.imshow(result, cmap='gray')

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

def detect_eyes(img):

    face_img = img.copy()

    eyes = eye_cascade.detectMultiScale(face_img)

    for (x,y,w,h) in eyes:
        cv2.rectangle(face_img, (x,y), (x+w,y+h), (255,255,255), 2)

    return face_img

result = detect_eyes(with_glass)
plt.imshow(result, cmap='gray')

eyes = eye_cascade.detectMultiScale(with_out_glass)

result = detect_eyes(group_photo)
plt.imshow(result, cmap='gray')
```

## Output

### Input Images

- Image with glasses

<img width="208" height="280" alt="image" src="https://github.com/user-attachments/assets/5e88fbb1-334d-498d-921a-9bb95d4ad473" />
  
- Image without glasses

<img width="215" height="285" alt="image" src="https://github.com/user-attachments/assets/17e20fef-d112-4917-a6d6-dcc8d67e47b6" />

- Group photo

<img width="281" height="297" alt="image" src="https://github.com/user-attachments/assets/14629438-3870-4a1a-8215-156aa7b519cd" />
  

### Face Detection


<img width="193" height="282" alt="image" src="https://github.com/user-attachments/assets/dea037f2-aa49-48f1-a53c-4f3fb309565e" />
<img width="195" height="296" alt="image" src="https://github.com/user-attachments/assets/a7ec2d1a-e023-426f-a6fa-a06f30b10bee" />
<img width="272" height="280" alt="image" src="https://github.com/user-attachments/assets/fa199b4d-1980-4149-b984-a1aceb819999" />


### Eye Detection


<img width="206" height="287" alt="image" src="https://github.com/user-attachments/assets/5507abdd-d624-40f7-8795-8e9d7c4fb17b" />
<img width="275" height="292" alt="image" src="https://github.com/user-attachments/assets/2bfedf80-7744-4ac8-9468-ba47c00f09ed" />


## Result

Thus, face detection and eye detection were successfully implemented on static images using OpenCV and Haar Cascade Classifiers.# Face-Detection-with-Haar-Cascades
