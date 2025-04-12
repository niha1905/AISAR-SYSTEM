# Pre-trained Models

This directory is used to store pre-trained models for object detection. Due to their size, the models aren't included directly in the repository.

## Required Models

For the video analysis system to function properly, the following models are needed:

1. **MobileNet SSD** - Used for object detection
   - `MobileNetSSD_deploy.prototxt` - Network architecture definition
   - `MobileNetSSD_deploy.caffemodel` - Pre-trained weights

## Obtaining the Models

The models can be downloaded from the following URLs:

- MobileNet SSD prototxt: https://github.com/chuanqi305/MobileNet-SSD/raw/master/deploy.prototxt
- MobileNet SSD caffemodel: https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel

Alternatively, the system includes a fallback mechanism that uses OpenCV's built-in HOG detector for pedestrian detection and Haar cascade for vehicle detection if the models aren't available.

## Model Information

### MobileNet SSD

- This is a Single Shot MultiBox Detector (SSD) with a MobileNet backbone
- It can detect 20 classes from the PASCAL VOC dataset, including:
  - Person, car, bus, bicycle, motorcycle, and other common objects
- The model has been trained on the COCO dataset
- It provides a good balance between accuracy and speed for real-time applications
