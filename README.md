# Offroad Semantic Segmentation using DINOv2

## Overview
This project performs semantic segmentation on offroad terrain using a pretrained DINOv2 backbone.

## Approach
- Backbone: DINOv2 (Vision Transformer)
- Head: Custom CNN segmentation head
- Loss: CrossEntropy + Dice Loss

## Training Details
- Epochs: 10
- Batch Size: 2
- Learning Rate: 1e-4

## Results
- IoU Score: 0.35

## How to Run
python train_segmentation.py  
python visualize.py