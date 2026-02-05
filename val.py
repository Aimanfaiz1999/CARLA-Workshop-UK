from ultralytics import YOLO
import torch
import os

# =========================
# PATHS
# =========================
base_model_path = "/home/habes/Documents/PythonAPI/Datasets/runs/detect/pole_model/detect/train/weights/best.pt"
data_yaml = "/home/habes/Documents/PythonAPI/examples/Workshop@Uk/dst1t5/dataset.yaml"
out_dir = "/home/habes/Documents/PythonAPI/examples/Workshop@Uk"
metrics_file = f"{out_dir}/metrics.txt"

os.makedirs(out_dir, exist_ok=True)

# =========================
# MODELS TO EVALUATE
# =========================
models = {
    "global": "/home/habes/Documents/PythonAPI/examples/runs/detect/train2/weights/best.pt",
}

# =========================
# HELPER: LOAD MODEL SAFELY
# =========================
def load_yolo_model(model_path):
    """
    Supports:
    - Federated checkpoints with {'state_dict': ...}
    - Ultralytics YOLO .pt files
    """
    ckpt = torch.load(model_path, map_location="cpu")

    # Case 1: federated state_dict
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model = YOLO(base_model_path)
        model.model.load_state_dict(ckpt["state_dict"], strict=False)
        round_id = ckpt.get("round", "N/A")
        return model, round_id

    # Case 2: full YOLO checkpoint
    model = YOLO(model_path)
    return model, "N/A"


# =========================
# 1️⃣ EVALUATE GLOBAL MODEL
# =========================
print("🔍 Evaluating GLOBAL model...")

global_model, global_round = load_yolo_model(models["global"])
global_results = global_model.val(
    data=data_yaml, imgsz=768, batch=32, verbose=False
)

global_map50 = global_results.box.map50

# =========================
# 2️⃣ EVALUATE ALL MODELS
# =========================
with open(metrics_file, "w") as f:
    f.write("=== Federated Validation Results (Same Dataset) ===\n\n")
    f.write(f"GLOBAL reference\n")
    f.write(f"Round:   {global_round}\n")
    f.write(f"mAP50:  {global_map50:.4f}\n\n")

    for name, path in models.items():
        print(f"🔍 Evaluating {name}...")

        model, round_id = load_yolo_model(path)

        results = model.val(
            data=data_yaml, imgsz=768, batch=32, verbose=False
        )


        delta_map = float(results.box.map50) - float(global_map50)


        f.write(f"--- {name.upper()} ---\n")
        f.write(f"Round:      {round_id}\n")
        f.write(f"mAP50:      {results.box.map50:.4f}\n")
        f.write(f"Recall:     {results.box.mr:.4f}\n\n")
        f.write(f"Δ mAP50:    {delta_map:+.4f}\n")
        
        f.write(f"mAP50-95:   {results.box.map:.4f}\n")
        f.write(f"Precision:  {results.box.mp:.4f}\n")
        

print(f"✅ Metrics saved to {metrics_file}")
