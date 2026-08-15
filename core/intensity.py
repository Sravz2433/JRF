import cv2
import numpy as np

def calculate_intensity(image, bbox):

    x1,y1,x2,y2 = map(int,bbox)

    roi = image[y1:y2,x1:x2]

    mean_intensity = np.mean(roi)

    integrated_density = np.sum(roi)

    return mean_intensity, integrated_density