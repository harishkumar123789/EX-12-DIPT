# Experiment 12: Face Detection with Haar Cascades
### Developed By : HARISH KUMAR S
### Register Number : 212224230091

### Aim:

To perform image processing operations such as ROI segmentation using Bitwise AND, handwriting detection using edge detection and contour analysis, and object detection with labels using the MobileNet-SSD model.

### Procedure:
1. Import the required libraries such as OpenCV, NumPy and Matplotlib.
2. Read the input image using cv2.imread().
3. ROI Segmentation: Define the Region of Interest (ROI), create a mask and apply the Bitwise AND operation to extract the selected region.
4. Handwriting Detection: Convert the image into grayscale and apply Gaussian Blur to reduce noise.
5. Apply Canny Edge Detection to identify edges in the handwriting image.
6. Find contours and filter them based on area. Draw bounding boxes around the detected handwriting regions.
7. Object Detection: Load the MobileNet-SSD pre-trained model and define the class labels.
8. Read the input image and convert it into a blob using cv2.dnn.blobFromImage().
9. Set the input to the model and perform object detection using net.forward().
10. Apply a confidence threshold of 0.5, identify object labels and draw bounding boxes around detected objects.
11. Display the final output image using Matplotlib.


### Program :
### STEP 1 : ROI Segmentation in an image using Bitwise AND :

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
# Step 1: Read the image and convert the image into RGB
image = cv2.imread(r"C:\Users\ADMIN\Downloads\vimal.jpeg")  # Replace with your image path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()
# Step 4: Set the pixels to display the ROI (Region of Interest)
# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)
# Place the ROI on the mask
mask[100:420, 200:550] = roi
# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)
# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('on')
plt.show()

```

### STEP 2 : Handwriting Detection in an image :
import os
import numpy as np
import matplotlib.pyplot as plt
config_file = r"C:\Users\ADMIN\Downloads\deploy.prototxt"
weights = r"C:\Users\ADMIN\Downloads\mobilenet_iter_73000.caffemodel"

# Load the MobileNet model
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 4: Create a class label and print the same
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor',21:'flagpost'}
# Step 5: Read the image
image = cv2.imread(r"C:\Users\ADMIN\Downloads\1111x.jpeg")  # Replace with your image path
(h, w) = image.shape[:2]
# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
# Step 6: Set the model and threshold to 0.5
net.setInput(blob)
detections = net.forward()
# Step 7: Flatten the index, confidence
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1])  # Get class index
        label = class_labels[index]  # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
# Step 8: Draw rectangles and labels on the image
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
# Step 9: Display the image using Matplotlib
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```
```
## Output :

### STEP 1 : ROI Segmentation in an image using Bitwise AND :
<img width="512" height="535" alt="Screenshot 2026-12-08 222412" src="https://github.com/user-attachments/assets/09c9bb0e-fff4-4764-971f-b7320c9c7c5d" />



<img width="530" height="530" alt="Screenshot 2026-12-08 222500" src="https://github.com/user-attachments/assets/416c090b-af6b-45a7-bae9-f95724fd728b" />


### STEP 2 : Handwriting Detection in an image :

<img width="325" height="345" alt="image" src="https://github.com/user-attachments/assets/d66fb2de-480d-450a-9cd1-2e7838e61c13" />
</br>

<img width="323" height="345" alt="image" src="https://github.com/user-attachments/assets/625d2000-fd76-45ef-869a-e7e6b78baa8c" />
</br>

<img width="322" height="329" alt="image" src="https://github.com/user-attachments/assets/a1e099d3-7a7f-4a7a-814a-585f0322e5d7" />



### STEP 3 : Object detection with labels in an image using MobileNet-SSD :

<img width="723" height="406" alt="Screenshot 2026-12-08 222540" src="https://github.com/user-attachments/assets/f26797a6-520e-4b97-a191-966c92ee16c1" />



### Result:

Thus, ROI segmentation, handwriting detection and object detection using the MobileNet-SSD model were successfully performed using OpenCV, and the detected regions and objects were displayed with appropriate bounding boxes and labels.
