import cv2
import numpy as np
import matplotlib.pyplot as plt


class IntensityProfile:

    def plot(self, image_path, save_path="output/intensity_profile.png"):

        # Read grayscale image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        # Invert image so dark bands become high intensity
        img = 255 - img

        # Mean intensity profile across the image
        profile = np.mean(img, axis=0)
        print("Image shape:", img.shape)
        print("Image ndim:", img.ndim)

        print("Profile type:", type(profile))
        print("Profile shape:", profile.shape)
        print("Profile ndim:", profile.ndim)

        # Plot profile
        plt.figure(figsize=(10, 4))

        x = np.arange(profile.shape[0])

        profile = np.asarray(profile).ravel()

        print("After ravel:", profile.shape)

        plt.plot(x, profile, linewidth=2)
        plt.fill_between(x, profile, alpha=0.3)

        plt.title("Intensity Profile")
        plt.xlabel("Migration Distance (pixels)")
        plt.ylabel("Intensity")
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        return save_path