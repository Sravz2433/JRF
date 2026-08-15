from ultralytics import YOLO

class GelDetector:

    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, image_path):

        results = self.model.predict(
            image_path,
            conf=0.25
        )

        return results