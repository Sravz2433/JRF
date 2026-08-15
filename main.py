import cv2
import os

from core.detector import GelDetector
from core.feature_extractor import FeatureExtractor
from core.intensity import calculate_intensity
from core.lane_detector import LaneDetector
from core.molecular_weight import MolecularWeightEstimator
from core.report_generator import save_csv
from core.visualizer import GelVisualizer
from core.intensity_profile import IntensityProfile

# --------------------------------------------------------
# Configuration
# --------------------------------------------------------

MODEL_PATH = "runs/detect/best.pt"

IMAGE_PATH = "D:/JRF/Code/input/gel_2.jpg"

OUTPUT_PATH = "output"

os.makedirs(OUTPUT_PATH, exist_ok=True)
def run_pipeline(IMAGE_PATH):
    print("="*70)
    print("Gel Electrophoresis Analysis Pipeline")
    print("="*70)

    # --------------------------------------------------------
    # Step 1 : Detection
    # --------------------------------------------------------

    print("\nStep 1 : Object Detection")

    detector = GelDetector(MODEL_PATH)

    results = detector.detect(IMAGE_PATH)

    print("✓ Detection Complete")


    print("\nStep 1.5 : Visualization")

    visualizer = GelVisualizer()

    visualizer.draw(
        IMAGE_PATH,
        results,
        "output/annotated_gel.png"
    )

    print("✓ Visualization Complete")
    
    print("="*70)
    print("Gel Electrophoresis Analysis Pipeline")
    print("="*70)

    # --------------------------------------------------------
    # Step 1 : Detection
    # --------------------------------------------------------

    print("\nStep 1 : Object Detection")

    detector = GelDetector(MODEL_PATH)

    results = detector.detect(IMAGE_PATH)

    print("✓ Detection Complete")
    img = cv2.imread(IMAGE_PATH)

    print("Image shape:", img.shape)
    print("\nStep 1.5 : Visualization")

    visualizer = GelVisualizer()

    visualizer.draw(
        IMAGE_PATH,
        results,
        "output/annotated_gel.png"
    )

    print("✓ Visualization Complete")
    # --------------------------------------------------------
    # Step 2 : Lane Detection
    # --------------------------------------------------------

    print("\nStep 2 : Lane Detection")

    lane_detector = LaneDetector()

    lanes = lane_detector.detect_lanes(IMAGE_PATH)

    print(f"✓ {len(lanes)} lanes detected")

    # --------------------------------------------------------
    # Step 3 : Feature Extraction
    # --------------------------------------------------------

    print("\nStep 3 : Feature Extraction")

    extractor = FeatureExtractor()

    df = extractor.extract(results)

    print(f"✓ {len(df)} objects extracted")

    # --------------------------------------------------------
    # Step 4 : Intensity Analysis
    # --------------------------------------------------------

    print("\nStep 4 : Intensity Analysis")

    gray = cv2.imread(
        IMAGE_PATH,
        cv2.IMREAD_GRAYSCALE
    )

    mean_intensity = []
    integrated_density = []

    for _, row in df.iterrows():

        bbox = [
            row["X1"],
            row["Y1"],
            row["X2"],
            row["Y2"]
        ]

        mean, density = calculate_intensity(
            gray,
            bbox
        )

        mean_intensity.append(mean)
        integrated_density.append(density)

    df["Mean_Intensity"] = mean_intensity
    df["Integrated_Density"] = integrated_density

    print("✓ Intensity calculated")
    

    profile = IntensityProfile()

    profile_path = profile.plot(
        IMAGE_PATH,
        "output/intensity_profile.png"
    )

    # --------------------------------------------------------
    # Step 5 : Molecular Weight
    # --------------------------------------------------------

    print("\nStep 5 : Molecular Weight Estimation")

    mw = MolecularWeightEstimator()

    # Example DNA ladder

    ladder_distance = [
        110,
        160,
        220,
        290,
        360,
        450
    ]

    ladder_bp = [
        1500,
        1000,
        750,
        500,
        250,
        100
    ]

    mw.fit_ladder(
        ladder_distance,
        ladder_bp
    )

    estimated_bp = []

    for _ in range(len(df)):

        bp = mw.estimate_bp(250)

        estimated_bp.append(bp)

    df["Estimated_BP"] = estimated_bp

    print("✓ Molecular weight estimated")

    # --------------------------------------------------------
    # Step 6 : Save CSV
    # --------------------------------------------------------

    csv_path = os.path.join(
        OUTPUT_PATH,
        "gel_analysis.csv"
    )

    save_csv(
        df,
        csv_path
    )

    print("\n✓ CSV saved")

    print(csv_path)

    print("\nPipeline Complete")

    print(df.head())
    

    return {
        "df": df,
        "results": results,
        "lanes": lanes,
        "annotated_image": "output/annotated_gel.png",
        "intensity_profile": profile_path,
        "csv": csv_path
    }
    
if __name__ == "__main__":
    run_pipeline(IMAGE_PATH)