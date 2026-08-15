import cv2
import os


class GelVisualizer:

    def __init__(self):

        self.colors = {
            "B": (0, 255, 0),      # Green
            "L": (0, 0, 255),      # Red
            "M": (255, 0, 0),      # Blue
            "P": (255, 255, 0),    # Cyan
            "Pc": (255, 0, 255)    # Magenta
        }

    def draw(
            self,
            image_path,
            results,
            output_path="output/annotated_gel.png"
    ):

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Unable to load image.")

        band_id = 1

        for result in results:

            for box in result.boxes:

                cls = int(box.cls[0])

                class_name = result.names[cls]

                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                color = self.colors.get(
                    class_name,
                    (255, 255, 255)
                )

                # Bounding Box
                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Center Point
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                cv2.circle(
                    image,
                    (cx, cy),
                    3,
                    color,
                    -1
                )

                label = f"{class_name} {confidence:.2f}"

                cv2.putText(
                    image,
                    label,
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1
                )

                if class_name == "B":

                    cv2.putText(
                        image,
                        f"Band {band_id}",
                        (x1, y2 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1
                    )

                    band_id += 1

        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        cv2.imwrite(
            output_path,
            image
        )

        print(
            f"Annotated image saved at: {output_path}"
        )

        return image