import cv2
import numpy as np


class LaneDetector:

    def __init__(self):
        pass

    def detect_lanes(self, image_path):

        image = cv2.imread(image_path)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # Sum intensity vertically
        vertical_profile = np.sum(
            gray,
            axis=0
        )

        # Normalize
        profile = (
            vertical_profile -
            np.min(vertical_profile)
        )

        profile = (
            profile /
            np.max(profile)
        )

        threshold = 0.3

        lane_pixels = np.where(
            profile > threshold
        )[0]

        lanes = []

        if len(lane_pixels) == 0:
            return lanes

        start = lane_pixels[0]

        for i in range(
                1,
                len(lane_pixels)
        ):

            if (
                lane_pixels[i]
                -
                lane_pixels[i-1]
                > 10
            ):

                end = lane_pixels[i-1]

                lanes.append(
                    (
                        start,
                        end
                    )
                )

                start = lane_pixels[i]

        lanes.append(
            (
                start,
                lane_pixels[-1]
            )
        )

        return lanes