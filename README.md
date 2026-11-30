# EXP-12: Image Processing and Object Detection

### Developed by 
### Name: MADHUMITHA R R
### Reg no: 212224240083

## Aim
To perform image processing operations, handwriting detection, and object detection using Python and OpenCV.



### 1. ROI (Region of Interest) Segmentation

**Description:**

To read an image, display the original image, extract a specific Region of Interest (ROI), and perform bitwise AND operation to display the segmented region.

**Program:**


```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert the image into RGB
image = cv2.imread('img.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 4: Set the pixels to display the ROI
roi = image[100:420, 200:550]

# Create a blank mask
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi

# Step 5: Perform bitwise conjunction
segmented_roi = cv2.bitwise_and(image, mask)

# Step 6: Display the segmented ROI
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
```

### 2. Handwriting Detection in an Image

**Description:**

To detect handwriting in an image using grayscale conversion, Gaussian blur, Canny edge detection, and contour detection.

**Code:**

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image
image = cv2.imread('your_image_1.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 3: Apply Gaussian blur
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

# Step 5: Use Canny edge detector
edges = cv2.Canny(blurred_image, 50, 150)

# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

# Step 6: Find contours
contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

# Step 7: Filter contours and draw bounding boxes
result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
```

### 3. Object Detection with Labels using MobileNet-SSD

**Description:**

To detect objects in an image using a pretrained MobileNet-SSD model and display the detected objects with labels and bounding boxes.

**Requirements:**

- deploy.prototxt
- mobilenet_iter_73000.caffemodel
- Input image: Bicycle.png

**Code:**

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Set the config file and weights
config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

# Step 2: Load the pretrained DNN model
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 4: Create class labels
class_labels = {
    0: 'background', 1: 'aeroplane', 2: 'bicycle',
    3: 'bird', 4: 'boat', 5: 'bottle',
    6: 'bus', 7: 'car', 8: 'cat',
    9: 'chair', 10: 'cow', 11: 'diningtable',
    12: 'dog', 13: 'horse', 14: 'motorbike',
    15: 'person', 16: 'pottedplant', 17: 'sheep',
    18: 'sofa', 19: 'train', 20: 'tvmonitor'
}

# Step 5: Read the image
image = cv2.imread('Bicycle.png')
(h, w) = image.shape[:2]

# Convert image to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(
    image, 0.007843, (300, 300), 127.5
)

# Step 6: Set the model and threshold
net.setInput(blob)
detections = net.forward()

# Step 7: Process detections
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:
        index = int(detections[0, 0, i, 1])
        label = class_labels[index]

        box = detections[0, 0, i, 3:7] * np.array(
            [w, h, w, h]
        )

        (startX, startY, endX, endY) = box.astype("int")

        # Step 8: Draw rectangles and labels
        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

# Step 9: Display the image
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

## Libraries Used

- Python
- OpenCV (cv2)
- NumPy
- Matplotlib

## Output

1. Original image and segmented ROI.

<img width="237" height="293" alt="image" src="https://github.com/user-attachments/assets/a4e789f0-dbe0-4f56-8adb-7f9a4023be5c" />
<img width="208" height="277" alt="image" src="https://github.com/user-attachments/assets/90a58a72-d7fe-420f-aeaf-1a219f32e750" />


2. Canny edge detection and handwriting detection result.

<img width="392" height="222" alt="image" src="https://github.com/user-attachments/assets/e990b4b1-0e38-424c-b5f6-1587abb7d26a" />
<img width="397" height="227" alt="image" src="https://github.com/user-attachments/assets/7c96a888-7166-46d9-9232-3f2e65b2382a" />


3. Object detection with labels and bounding boxes.

<img width="587" height="462" alt="image" src="https://github.com/user-attachments/assets/8dfb654c-c020-4078-b3c5-60f294cd8175" />


## Result

Thus, ROI segmentation, handwriting detection using Canny edge detection, and object detection using the MobileNet-SSD model were implemented successfully using Python and OpenCV.

---

**Submitted by:** MADHUMITHA R R  
**Register Number:** 212224240083
