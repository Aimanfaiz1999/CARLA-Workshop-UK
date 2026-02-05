import os

# ==========================
# CONFIG
# ==========================
folders = {
    "train_images": "/home/habes/Documents/PythonAPI/examples/Workshop@Uk/dst1t5/train/images",
    "train_labels": "/home/habes/Documents/PythonAPI/examples/Workshop@Uk/dst1t5/train/labels",
    "val_images": "/home/habes/Documents/PythonAPI/examples/Workshop@Uk/dst1t5/val/images",
    "val_labels": "/home/habes/Documents/PythonAPI/examples/Workshop@Uk/dst1t5/val/labels",
}

IMG_EXTS = [".jpg", ".jpeg", ".png"]

# ==========================
# COUNT FUNCTION
# ==========================
def count_files(path, exts=None):
    files = os.listdir(path)
    if exts:
        files = [f for f in files if any(f.lower().endswith(ext) for ext in exts)]
    return len(files)

# ==========================
# PRINT COUNTS
# ==========================
print("\n=== DATASET COUNTS ===")
for key, path in folders.items():
    if "images" in key:
        count = count_files(path, IMG_EXTS)
    else:
        count = count_files(path, [".txt"])
    print(f"{key}: {count}")
print("======================\n")
