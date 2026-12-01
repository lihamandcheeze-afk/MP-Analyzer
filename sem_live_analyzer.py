"""SEM Real-Time Microplastic Detection & Automated Analysis Dashboard.

This script monitors an SEM image output folder (or takes a direct image input),
runs YOLO11 / SAM instance segmentation, extracts particle morphology metrics
(area, perimeter, circularity, aspect ratio, shape classification), and renders
an annotated micrograph HUD alongside a live CSV data log.
"""

import argparse
import csv
import os
import queue
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

# Thread-safe queue for incoming SEM images
image_queue = queue.Queue()


class SEMFileHandler(FileSystemEventHandler):
    """Watches for new micrographs saved by the SEM software."""

    def __init__(self, target_queue):
        super().__init__()
        self.target_queue = target_queue

    def on_created(self, event):
        if event.is_directory:
            return
        ext = os.path.splitext(event.src_path)[1].lower()
        if ext in [".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"]:
            # Brief delay to allow SEM software to finish flushing the file to disk
            time.sleep(0.2)
            self.target_queue.put(event.src_path)


def compute_morphology(polygon, pixel_to_micron=1.0):
    """Calculates physical morphological parameters for a segmented particle."""
    poly_np = np.array(polygon, dtype=np.float32)
    area_px = cv2.contourArea(poly_np)
    perimeter_px = cv2.arcLength(poly_np, closed=True)

    # Physical dimensions (if calibration scale is provided)
    area_um2 = area_px * (pixel_to_micron**2)
    perimeter_um = perimeter_px * pixel_to_micron

    # Circularity = 4 * pi * Area / (Perimeter^2) -> 1.0 is a perfect circle
    circularity = (4 * np.pi * area_px) / (perimeter_px**2 + 1e-6)

    # Fitted minimum area bounding box for aspect ratio (length / width)
    if len(poly_np) >= 5:
        rect = cv2.minAreaRect(poly_np)
        dim1, dim2 = rect[1]
        length = max(dim1, dim2) * pixel_to_micron
        width = min(dim1, dim2) * pixel_to_micron
        aspect_ratio = (length / (width + 1e-6))
    else:
        aspect_ratio = 1.0
        length = perimeter_um / 2.0
        width = length

    # Heuristic shape type: fibers vs fragments vs beads
    if aspect_ratio >= 3.0:
        shape_type = "Fiber"
    elif circularity >= 0.75:
        shape_type = "Pellet/Bead"
    else:
        shape_type = "Fragment"

    # Centroid (cx, cy) in pixels
    cx = int(poly_np[:, 0].mean())
    cy = int(poly_np[:, 1].mean())

    return {
        "area_px": area_px,
        "area_um2": area_um2,
        "perimeter_um": perimeter_um,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "length_um": length,
        "width_um": width,
        "shape_type": shape_type,
        "centroid": (cx, cy),
    }


POLYMER_DENSITIES = {
    "pet": 1.38,
    "pvc": 1.40,
    "nylon": 1.14,
    "ps": 1.05,
    "pe": 0.94,
    "pp": 0.90,
    "plastic": 1.05,
}

# Standard laboratory constants for water filtration
FILTER_AREA_UM2 = np.pi * (12500.0 ** 2)  # Standard 25 mm diameter filter membrane (~4.91e8 um2)
SAMPLE_WATER_VOLUME_L = 1.0  # Assumed standard 1.0 Liter filtered water volume


def estimate_volume_and_mass(morph, class_name, material_category):
    """Estimates 3D volume (um3) and mass (micrograms) based on morphology and polymer density."""
    if material_category != "Microplastic":
        return 0.0, 0.0

    length = morph["length_um"]
    width = max(morph["width_um"], 0.1)
    area = morph["area_um2"]
    shape = morph["shape_type"]

    # 3D Volume estimation (um3)
    if shape == "Fiber":
        # Cylindrical model: V = pi * (w/2)^2 * L
        volume_um3 = np.pi * ((width / 2.0) ** 2) * length
    elif shape == "Pellet/Bead":
        # Spherical model: V = 4/3 * pi * (w/2)^3
        volume_um3 = (4.0 / 3.0) * np.pi * ((width / 2.0) ** 3)
    else:
        # Fragment/Film model: V = Area * (thickness ~ width/3)
        thickness = max(width / 3.0, 0.5)
        volume_um3 = area * thickness

    # Polymer density lookup (g/cm3) -> 1 g/cm3 = 1e-6 ug/um3
    cls_lower = class_name.lower()
    density = 1.05  # default density in g/cm3
    for key, val in POLYMER_DENSITIES.items():
        if key in cls_lower:
            density = val
            break

    mass_ug = volume_um3 * density * 1e-6  # mass in micrograms (ug)
    return round(volume_um3, 2), round(mass_ug, 4)


# Overlay color per material category (categorical slots 1-3 of the reference palette, distinguishable under
# color-vision deficiency); anything else is drawn gray
CATEGORY_COLORS = {"Microplastic": "#2a78d6", "Mineral / Inorganic": "#eb6834", "Organic Matter": "#1baf7a"}


def _bgr(hex_color):
    return tuple(int(hex_color[i : i + 2], 16) for i in (5, 3, 1))


def describe_detection(mp_count):
    """Summarize whether the scan found microplastics.

    This is a detection result, not a drinking-water safety rating: imaging only sees particles above the
    instrument's size limit and cannot identify polymers, so it cannot establish whether water is safe to drink.
    """
    return "MICROPLASTICS DETECTED" if mp_count else "NO MICROPLASTICS DETECTED"


def load_ground_truth_polygons(label_path, width, height):
    """Loads YOLO segmentation polygons and converts normalized coordinates to pixels."""
    polygons = []
    with open(label_path) as labels:
        for line in labels:
            values = line.split()
            if len(values) < 7 or len(values[1:]) % 2:
                continue
            coordinates = np.array([float(value) for value in values[1:]], dtype=np.float32).reshape(-1, 2)
            coordinates[:, 0] *= width
            coordinates[:, 1] *= height
            polygons.append(coordinates)
    return polygons


def polygon_iou(first_polygon, second_polygon, width, height):
    """Calculates intersection over union for two pixel-coordinate polygons."""
    first_mask = np.zeros((height, width), dtype=np.uint8)
    second_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(first_mask, [np.round(first_polygon).astype(np.int32)], 1)
    cv2.fillPoly(second_mask, [np.round(second_polygon).astype(np.int32)], 1)
    intersection = np.logical_and(first_mask, second_mask).sum()
    union = np.logical_or(first_mask, second_mask).sum()
    return intersection / union if union else 0.0


def calculate_false_positive_rate(predicted_polygons, ground_truth_polygons, width, height, iou_threshold=0.5):
    """Calculates unmatched predictions divided by all predictions at a given polygon IoU."""
    if not predicted_polygons:
        return 0.0
    matched_truth = set()
    false_positives = 0
    for predicted_polygon in predicted_polygons:
        best_match = max(
            (
                (polygon_iou(predicted_polygon, truth_polygon, width, height), index)
                for index, truth_polygon in enumerate(ground_truth_polygons)
                if index not in matched_truth
            ),
            default=(0.0, None),
        )
        if best_match[0] >= iou_threshold:
            matched_truth.add(best_match[1])
        else:
            false_positives += 1
    return false_positives / len(predicted_polygons)


def analyze_image(
    image_path,
    model,
    conf_thresh=0.3,
    pixel_to_micron=1.0,
    output_dir=None,
    csv_path=None,
    water_vol_l=SAMPLE_WATER_VOLUME_L,
    ground_truth_dir=None,
    iou_threshold=0.5,
    show_labels=True,
    hud=True,
):
    """Runs segmentation inference, calculates morphology, PPM prediction, and logs metrics.

    The annotated image fills and outlines each particle in its category color; `show_labels` adds "#id class" tags
    and `hud` adds the summary banner across the top.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"[-] Could not read image: {image_path}")
        return None, []

    # Run YOLO11-seg inference
    results = model.predict(img, conf=conf_thresh, verbose=False)[0]
    annotated = img.copy()
    h, w = img.shape[:2]
    drawn = []  # (polygon, color, label) drawn after the loop so fills can be blended in one pass

    ground_truth_path = Path(ground_truth_dir) / f"{Path(image_path).stem}.txt" if ground_truth_dir else None
    ground_truth_polygons = None
    if ground_truth_path and ground_truth_path.is_file():
        ground_truth_polygons = load_ground_truth_polygons(ground_truth_path, w, h)

    # Calculate Field of View (FOV) area in um2
    fov_area_um2 = (w * pixel_to_micron) * (h * pixel_to_micron)

    particle_data = []
    total_mp_mass_ug = 0.0

    if results.masks is not None and results.boxes is not None:
        for i, (polygon, box) in enumerate(zip(results.masks.xy, results.boxes)):
            if len(polygon) < 3:
                continue

            morph = compute_morphology(polygon, pixel_to_micron)
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = model.names.get(cls_id, f"Class {cls_id}")

            # Categorize material type based on model class names
            cls_lower = cls_name.lower()
            if any(k in cls_lower for k in ["plastic", "fiber", "fragment", "pellet", "film", "pe", "pp", "pet", "pvc", "ps", "nylon", "polymer"]):
                material_category = "Microplastic"
            elif any(k in cls_lower for k in ["organic", "algae", "diatom", "bio", "cell", "debris", "wood", "cellulose", "tissue"]):
                material_category = "Organic Matter"
            elif any(k in cls_lower for k in ["mineral", "sand", "silica", "rock", "crystal", "salt"]):
                material_category = "Mineral / Inorganic"
            else:
                material_category = "Microplastic" if "person" not in cls_lower and "bus" not in cls_lower else "Test / Generic"

            # Estimate 3D Volume and Mass (ug)
            vol_um3, mass_ug = estimate_volume_and_mass(morph, cls_name, material_category)
            if material_category == "Microplastic":
                total_mp_mass_ug += mass_ug

            cx, cy = morph["centroid"]
            particle_info = {
                "confidence_pct": round(conf * 100, 1),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "image": os.path.basename(image_path),
                "particle_id": i + 1,
                "material_category": material_category,
                "class_name": cls_name,
                "shape_type": morph["shape_type"],
                "area_um2": round(morph["area_um2"], 2),
                "est_volume_um3": vol_um3,
                "est_mass_ug": mass_ug,
                "perimeter_um": round(morph["perimeter_um"], 2),
                "length_um": round(morph["length_um"], 2),
                "width_um": round(morph["width_um"], 2),
                "aspect_ratio": round(morph["aspect_ratio"], 2),
                "circularity": round(morph["circularity"], 3),
                "centroid_x_px": cx,
                "centroid_y_px": cy,
            }
            particle_data.append(particle_info)

            color = _bgr(CATEGORY_COLORS.get(material_category, "#8a8984"))
            drawn.append((polygon.astype(np.int32), color, f"#{i + 1} {cls_name.split('_')[-1]}"))

    thickness = max(1, round(max(h, w) / 900))
    fills = annotated.copy()
    for polygon, color, _ in drawn:
        cv2.fillPoly(fills, [polygon], color)
    cv2.addWeighted(fills, 0.35, annotated, 0.65, 0, annotated)
    for polygon, color, label in drawn:
        cv2.polylines(annotated, [polygon], True, color, thickness, cv2.LINE_AA)
        if show_labels:
            x, y = polygon.min(0)
            scale = 0.4 * thickness
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            y = max(y, th + 4)
            cv2.rectangle(annotated, (x, y - th - 4), (x + tw + 4, y), color, -1)
            cv2.putText(annotated, label, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)

    false_positive_rate = None
    if ground_truth_polygons is not None:
        false_positive_rate = calculate_false_positive_rate(
            list(results.masks.xy) if results.masks is not None else [],
            ground_truth_polygons,
            w,
            h,
            iou_threshold,
        )

    # Calculate Extrapolated Sample PPM (mg / L)
    # Total mass on filter = (mass in FOV) * (Filter Area / FOV Area)
    # PPM = (Total mass in mg) / (Water volume in Liters)
    if fov_area_um2 > 0 and total_mp_mass_ug > 0:
        filter_scaling_factor = FILTER_AREA_UM2 / fov_area_um2
        total_sample_mass_mg = (total_mp_mass_ug * 1e-3) * filter_scaling_factor
        predicted_ppm = round(total_sample_mass_mg / max(water_vol_l, 0.01), 3)
    else:
        predicted_ppm = 0.0

    # Calculate summary tallies
    mp_count = sum(1 for p in particle_data if p["material_category"] == "Microplastic")
    org_count = sum(1 for p in particle_data if p["material_category"] == "Organic Matter")
    min_count = sum(1 for p in particle_data if p["material_category"] == "Mineral / Inorganic")
    total_area_um2 = sum(p["area_um2"] for p in particle_data)

    has_both = (mp_count > 0) and (org_count > 0 or min_count > 0)

    detection_result = describe_detection(mp_count)

    # Attach predicted PPM, detection result, microplastic count, and class_name/class_name2 to each particle record
    for p in particle_data:
        p["sample_est_ppm"] = predicted_ppm
        p["detection_result"] = detection_result
        p["microplastic_count"] = mp_count
        p["false_positive_rate"] = false_positive_rate if false_positive_rate is not None else "N/A"
        orig_class = p["class_name"]
        if has_both:
            if p["material_category"] == "Microplastic":
                p["class_name"] = orig_class
                p["class_name2"] = ""
            else:
                p["class_name"] = ""
                p["class_name2"] = orig_class
        else:
            p["class_name"] = orig_class
            p["class_name2"] = ""

    # Add HUD Banner at top
    if hud:
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (w, 65), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0, annotated)

    # Green = nothing detected, orange = microplastics detected
    result_color = (0, 165, 255) if mp_count else (0, 255, 0)

    hud_line1 = f"SEM ANALYSIS | File: {os.path.basename(image_path)} | Particles: {len(particle_data)} (MPs: {mp_count}, Org: {org_count})"
    hud_line2 = f"{detection_result} | Est. {predicted_ppm:.3f} mg/L | MP Mass: {total_mp_mass_ug:.2f} ug | Not a safety rating"
    if hud:
        cv2.putText(annotated, hud_line1, (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(annotated, hud_line2, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, result_color, 2)

    # Save annotated image
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_filename = f"annotated_{os.path.basename(image_path)}"
        out_filepath = os.path.join(output_dir, out_filename)
        cv2.imwrite(out_filepath, annotated)

    # Append to CSV log
    if csv_path and particle_data:
        file_exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            fieldnames = [
                "confidence_pct", "sample_est_ppm", "detection_result", "microplastic_count", "false_positive_rate", "timestamp", "image", "particle_id",
                "material_category", "class_name", "class_name2", "shape_type", "est_mass_ug",
                "est_volume_um3", "area_um2", "perimeter_um", "length_um",
                "width_um", "aspect_ratio", "circularity", "centroid_x_px", "centroid_y_px"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            for p in particle_data:
                writer.writerow(p)

    return annotated, particle_data


def run_watcher(model, watch_dir, output_dir, csv_path, conf_thresh, scale, headless=False, ground_truth_dir=None, iou_threshold=0.5):
    """Monitors folder for incoming SEM micrographs in real time."""
    os.makedirs(watch_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    event_handler = SEMFileHandler(image_queue)
    observer = Observer()
    observer.schedule(event_handler, path=watch_dir, recursive=False)
    observer.start()

    print("\n" + "=" * 65)
    print("🔬 SEM REAL-TIME MICROPLASTIC ANALYZER RUNNING")
    print("=" * 65)
    print(f"• Watch Directory   : {os.path.abspath(watch_dir)}")
    print(f"• Output Directory  : {os.path.abspath(output_dir)}")
    print(f"• CSV Report Log    : {os.path.abspath(csv_path)}")
    print(f"• Confidence Thresh : {conf_thresh}")
    print(f"• Pixel Scale       : {scale} um/pixel")
    print("• Status            : Waiting for SEM micrographs... (Press 'q' to quit)")
    print("=" * 65 + "\n")

    window_name = "SEM Real-Time Microplastic Detection Dashboard"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 800)

        # Standby display
        standby = np.zeros((800, 1280, 3), dtype=np.uint8)
        cv2.putText(
            standby,
            "SEM STANDBY: Listening for incoming micrograph scans...",
            (180, 400),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 180),
            2,
        )
        cv2.imshow(window_name, standby)

    try:
        while True:
            try:
                img_path = image_queue.get_nowait()
                print(f"[SEM Event] Acquired new image: {os.path.basename(img_path)}")
                annotated, particles = analyze_image(
                    img_path,
                    model,
                    conf_thresh,
                    scale,
                    output_dir,
                    csv_path,
                    ground_truth_dir=ground_truth_dir,
                    iou_threshold=iou_threshold,
                )

                if annotated is not None:
                    print(f"  └─► Detected {len(particles)} particles. Saved annotation and logged metrics.")
                    if not headless:
                        cv2.imshow(window_name, annotated)

            except queue.Empty:
                pass

            if not headless:
                key = cv2.waitKey(30) & 0xFF
                if key in [ord("q"), 27]:
                    break
            else:
                time.sleep(0.1)

    finally:
        observer.stop()
        observer.join()
        if not headless:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="SEM Real-time Microplastic Analyzer")
    parser.add_argument("--model", type=str, default="yolo11n-seg.pt", help="Path to segmentation model (.pt)")
    parser.add_argument("--watch", type=str, default="./sem_images", help="Folder to monitor for SEM output")
    parser.add_argument("--output", type=str, default="./sem_annotated", help="Folder to save annotated micrographs")
    parser.add_argument("--csv", type=str, default="./particle_metrics.csv", help="Path to CSV analytics log")
    parser.add_argument("--image", type=str, default=None, help="Process a single SEM image directly instead of watching")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale: microns (um) per pixel")
    parser.add_argument("--ground-truth-dir", type=str, default=None, help="Folder with matching YOLO segmentation labels for FPR calculation")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Polygon IoU threshold for a true-positive match")
    parser.add_argument("--headless", action="store_true", help="Run without graphical display window")

    args = parser.parse_args()

    print(f"Loading segmentation model: {args.model}...")
    model = YOLO(args.model)

    if args.image:
        print(f"Processing single image: {args.image}")
        annotated, particles = analyze_image(
            args.image,
            model,
            args.conf,
            args.scale,
            args.output,
            args.csv,
            ground_truth_dir=args.ground_truth_dir,
            iou_threshold=args.iou_threshold,
        )
        print(f"Done. Detected {len(particles)} particles.")
        if annotated is not None and not args.headless:
            cv2.imshow("SEM Microplastic Analysis", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        run_watcher(
            model=model,
            watch_dir=args.watch,
            output_dir=args.output,
            csv_path=args.csv,
            conf_thresh=args.conf,
            scale=args.scale,
            headless=args.headless,
            ground_truth_dir=args.ground_truth_dir,
            iou_threshold=args.iou_threshold,
        )


if __name__ == "__main__":
    main()
