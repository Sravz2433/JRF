import pandas as pd

class FeatureExtractor:

    def extract(self, results):

        data = []

        for result in results:

            for box in result.boxes:

                cls = int(box.cls[0])

                conf = float(box.conf[0])

                x1,y1,x2,y2 = box.xyxy[0].tolist()

                width = x2 - x1
                height = y2 - y1

                area = width * height

                data.append({

                    "Class": cls,
                    "Confidence": conf,

                    "X1": x1,
                    "Y1": y1,
                    "X2": x2,
                    "Y2": y2,

                    "Width": width,
                    "Height": height,
                    "Area": area
                })

        return pd.DataFrame(data)