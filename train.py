from ultralytics import YOLO

# ==========================
# CONFIG
# ==========================
MODEL = "yolov8m.pt"
DATA = "/home/habes/Documents/PythonAPI/examples/Workshop@Uk/dst1t5/dataset.yaml"
IMGSZ = 1024
BATCH = 16
DEVICE = 0  # GPU

def print_metrics(results, stage_name):
    """
    Utility function to print important detection metrics
    """
    metrics = results.results_dict

    print("\n" + "=" * 50)
    print(f"📊 METRICS AFTER {stage_name.upper()}")
    print("=" * 50)

    print(f"Precision (B)     : {metrics.get('metrics/precision(B)', 'N/A'):.4f}")
    print(f"Recall (B)        : {metrics.get('metrics/recall(B)', 'N/A'):.4f}")
    print(f"mAP@0.50 (B)      : {metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"mAP@0.50–0.95 (B) : {metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")

    print("\nLosses (Validation):")
    print(f"val/box_loss      : {metrics.get('val/box_loss', 'N/A'):.4f}")
    print(f"val/cls_loss      : {metrics.get('val/cls_loss', 'N/A'):.4f}")
    print(f"val/dfl_loss      : {metrics.get('val/dfl_loss', 'N/A'):.4f}")

    print("=" * 50 + "\n")


# ==========================
# STAGE 1: MAIN TRAINING
# ==========================
print("\n🚀 Starting MAIN training phase...\n")

model = YOLO(MODEL)

results_main = model.train(
    data=DATA,
    epochs=150,
    imgsz=IMGSZ,
    batch=BATCH,
    device=DEVICE,
    optimizer="AdamW",
    lr0=0.003,
    lrf=0.01,
    weight_decay=0.0005,
    cos_lr=True,

    # Augmentations optimized for 1-class localization
    mosaic=0.2,
    mixup=0.0,
    copy_paste=0.0,
    scale=0.2,
    translate=0.1,
    degrees=0.0,
    shear=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,

    close_mosaic=30,
    patience=30,
    workers=8,
    plots=True,
)

# ---- Print metrics after main training
print_metrics(results_main, stage_name="main training")


# ==========================
# STAGE 2: FINE-TUNING
# ==========================
print("\n🧪 Starting FINE-TUNING phase...\n")

model = YOLO("runs/detect/train/weights/last.pt")

results_ft = model.train(
    data=DATA,
    epochs=40,
    imgsz=IMGSZ,
    batch=BATCH,
    device=DEVICE,
    resume=True,

    # Very low learning rate for box tightening
    lr0=1e-4,
    lrf=1e-5,
    cos_lr=True,
    close_mosaic=40,
)

# ---- Print metrics after fine-tuning
print_metrics(results_ft, stage_name="fine tuning")
