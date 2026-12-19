# Real-Time Highway Traffic Analytics

An end-to-end computer-vision pipeline for aerial highway monitoring: YOLO11n vehicle detection fine-tuning, ByteTrack multi-object tracking inside polygon lane ROIs, bird's-eye-view homography speed estimation, congestion scoring, spatial hotspot mapping, and Fundamental Traffic Diagram analytics.

**Kaggle notebook:** https://www.kaggle.com/code/hamidabedinlou/real-time-highway-traffic-analytics (Version 2, successful 9m 14s GPU run)

## Pipeline

1. **Dataset audit** — parses every YOLO label file before training to check image sizes, annotation counts, and empty labels, then plots vehicles-per-image and bounding-box area distributions.
2. **Zero-shot baseline** — COCO-pretrained YOLO11n (car/bus/truck classes) on a sample highway image.
3. **Fine-tuning** — YOLO11n trained on the top-view vehicle dataset with cosine LR scheduling and early-stopping patience.
4. **Evaluation** — training/validation loss curves, normalized confusion matrix, and validation Precision / Recall / mAP.
5. **Tracking & telemetry** — ByteTrack persistent IDs inside exact polygon lane ROIs (`cv2.pointPolygonTest`), per-frame lane counts, cumulative unique throughput, and CSV telemetry exports.
6. **Speed estimation** — lane polygons are mapped to metric bird's-eye-view coordinates with `cv2.getPerspectiveTransform`; rolling-window vehicle speeds (km/h), dwell time, and slow/stalled-vehicle flagging are derived from the projected positions.
7. **Analytics dashboard** — EMA-smoothed lane density over time, density-vs-speed Fundamental Diagram, congestion-state shares, per-lane speed distributions, and a Gaussian hotspot heatmap.
8. **ONNX export** — the fine-tuned checkpoint is exported to ONNX with a single-frame latency benchmark.

## Data

- **Dataset:** [Top-View Vehicle Detection Image Dataset](https://www.kaggle.com/datasets/farzadnekouei/top-view-vehicle-detection-image-dataset) (Kaggle, attached as notebook input)
- **Train:** 536 images, 5,615 annotated boxes, 0 empty labels
- **Validation:** 90 images, 937 annotated boxes, 0 empty labels
- All images are 640×640. No separate test split is audited in the notebook; the sample image/video used for the before/after and tracking demos come from the attached dataset.

## Results (executed Kaggle run)

| Metric | Score |
|---|---|
| Validation Precision | 0.9244 |
| Validation Recall | 0.9360 |
| Validation mAP@50 | 0.9686 |
| Validation mAP@50-95 | 0.7261 |

- Training ran the full configured 80 epochs (patience 25, no early stop); the best checkpoint was used for evaluation.
- Sample image detections: **5** with the COCO-pretrained model vs **7** after fine-tuning.
- Tracking demo: 601 frames (~20 s clip), **18 unique vehicles** in the left lane and **14** in the right lane. The per-lane speed summary covers 17 left-lane and 14 right-lane vehicles with enough track history: mean speed ≈ **103.1 km/h** (left) and **102.8 km/h** (right), median dwell ≈ 2.0 s per lane.
- Both lanes stayed in the **Smooth** congestion state for essentially the whole clip (EMA counts never approached the moderate/heavy thresholds of 5/10 active vehicles).
- ONNX export succeeded; the notebook's latency benchmark reported **10.94 ms/frame (≈91 FPS)**. Note that this benchmark times the PyTorch model's `predict` call after export, not an ONNX Runtime session, so treat it as a model-latency estimate rather than a measured ONNX Runtime figure.

## Limitations

- Speeds depend entirely on the hardcoded lane polygons and approximate calibration (11 m × 60 m road section); no independent ground-truth speed validation is included, so km/h values are estimates, not enforcement-grade measurements.
- "Real-time" is demonstrated offline on a single 20-second clip, not on a live camera stream.
- The congestion thresholds were never triggered in the demo clip, so moderate/heavy behaviour is untested.
- Validation metrics come from the dataset's own validation split; generalization to other cameras, altitudes, weather, or night scenes is not measured.
- The dataset license should be checked on its Kaggle page before any commercial reuse.

## Running it

The notebook is designed for Kaggle (GPU + internet enabled, dataset attached). It auto-discovers the dataset under `/kaggle/input`, writes a corrected `data_fixed.yaml`, installs `ultralytics` and `lapx`, and produces `traffic_telemetry.csv`, `vehicle_tracks_summary.csv`, an annotated MP4, and the exported ONNX model in `/kaggle/working`.

## Tech stack

Python · PyTorch · Ultralytics YOLO11 · ByteTrack · OpenCV · NumPy · pandas · Matplotlib · Seaborn
