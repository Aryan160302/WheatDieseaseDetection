import os
import shutil
import random

# ✅ Final 4 Classes for North India
target_classes = ['Healthy', 'Brown Rust', 'Yellow Rust', 'Smut']

# ✅ Class alias mapping from folder names
folder_to_class_map = {
    'healthy': 'Healthy',
    'brownrust': 'Brown Rust',
    'yellowrust': 'Yellow Rust',
    'striperust': 'Yellow Rust',
    'stripe_rust': 'Yellow Rust',
    'loosesmut': 'Smut'
}

# ✅ Source folders to scan
sources = [
    "datasets/Dataset",
    "datasets/wheat_leaf"
]

# ✅ Output structure
base_output = "wheat_disease_dataset"
splits = ['train', 'valid', 'test']
split_ratio = [0.7, 0.2, 0.1]

# ✅ Create folders
for split in splits:
    for cls in target_classes:
        os.makedirs(os.path.join(base_output, split, cls), exist_ok=True)

# ✅ Normalize folder to class
def normalize_class(folder):
    key = folder.lower().replace(" ", "").replace("-", "").replace("_", "")
    return folder_to_class_map.get(key)

# ✅ Process each file
for dataset in sources:
    for root, dirs, files in os.walk(dataset):
        for file in files:
            if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            folder = os.path.basename(os.path.dirname(os.path.join(root, file)))
            cls = normalize_class(folder)
            if cls not in target_classes:
                continue
            rand = random.random()
            split = 'train' if rand < split_ratio[0] else 'valid' if rand < sum(split_ratio[:2]) else 'test'
            src = os.path.join(root, file)
            dst = os.path.join(base_output, split, cls, file)
            shutil.copy2(src, dst)

print("✅ Dataset combined and split into wheat_disease_dataset/")
