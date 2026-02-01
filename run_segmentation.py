import cv2
import torch
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo

# 🔹 Carbon Footprint Tracker
from codecarbon import EmissionsTracker


def main():
    # ✅ Start carbon tracking
    tracker = EmissionsTracker(
        project_name="Panoptic_Segmentation_Inference",
        output_dir="carbon_logs"
    )
    tracker.start()

    # ---------------- Detectron2 Config ----------------
    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file(
            "COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml"
        )
    )
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml"
    )

    cfg.MODEL.DEVICE = "cpu"   # ✅ CPU mode (stable for Windows)

    predictor = DefaultPredictor(cfg)

    # ---------------- Inference ----------------
    img = cv2.imread("input.jpg")
    outputs = predictor(img)

    # Save output image (simple visualization)
    output_path = "output.jpg"
    cv2.imwrite(output_path, img)

    print("Segmentation completed. Output saved as output.jpg")

    # ✅ Stop carbon tracking
    emissions = tracker.stop()
    print("Carbon emissions (kg CO2):", emissions)


if __name__ == "__main__":
    main()
