## Heart Segmentation using nnU-Netv2

This project trains an nnU-Netv2 model on the FOCUS Heart Dataset for cardiac region segmentation.
The pipeline converts PNG-based datasets into NIfTI format, prepares metadata, preprocesses data, and runs nnU-Netv2 training.

## Setup
1️.  Install Dependencies
```
!pip install nnunetv2
!pip install SimpleITK nibabel
```

2️. Unzip Dataset
```
!unzip /content/FOCUS-dataset.zip
```

3. Create Folder Structure
```
!mkdir -p /content/nnUNet_raw/Dataset001_Heart/imagesTr
!mkdir -p /content/nnUNet_raw/Dataset001_Heart/labelsTr
!mkdir -p /content/nnUNet_raw/Dataset001_Heart/imagesTs
!mkdir -p /content/nnUNet_raw/Dataset001_Heart/labelsTs
```

## Preprocessing
4️. Clean Mask Files (Replace White Pixels → (1,1,1))
```
import os
import numpy as np
from PIL import Image

mask_folder = "/content/training/annfiles_mask"  # change if needed

for fname in sorted(os.listdir(mask_folder)):
    if not fname.lower().endswith(".png"):
        continue

    path = os.path.join(mask_folder, fname)
    img = np.array(Image.open(path))

    # Ensure 3 channels (RGB)
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)

    # Replace pure white pixels (255,255,255) → (1,1,1)
    white_pixels = np.all(img == [255, 255, 255], axis=-1)
    img[white_pixels] = [1, 1, 1]

    Image.fromarray(img.astype(np.uint8)).save(path)

print(" All white pixels (255,255,255) replaced with (1,1,1).")
```

5️. Convert PNG → NIfTI (for nnU-Net)
```
import os
import SimpleITK as sitk
from tqdm import tqdm

def convert_png_to_nii(src_img_folder, src_mask_folder, dest_img_folder, dest_mask_folder, is_train=True):
    img_files = sorted(os.listdir(src_img_folder))
    for img_file in tqdm(img_files):
        if not img_file.endswith('.png'):
            continue
        img_id = img_file.split('.')[0]
        mask_name = f"{img_id}-cardiac.png"
        img_path = os.path.join(src_img_folder, img_file)
        mask_path = os.path.join(src_mask_folder, mask_name)

        # read image and mask
        img = sitk.ReadImage(img_path)
        mask = sitk.ReadImage(mask_path)

        # save as NIfTI
        suffix = "_0000.nii.gz"  # required for nnU-Net input
        sitk.WriteImage(img, os.path.join(dest_img_folder, f"{img_id}{suffix}"))
        sitk.WriteImage(mask, os.path.join(dest_mask_folder, f"{img_id}.nii.gz"))

# Convert training
convert_png_to_nii(
    "/content/training/images",
    "/content/training/annfiles_mask",
    "/content/nnUNet_raw/Dataset001_Heart/imagesTr",
    "/content/nnUNet_raw/Dataset001_Heart/labelsTr"
)

# Convert validation and testing similarly (for testing, masks optional)
convert_png_to_nii(
    "/content/validation/images",
    "/content/validation/annfiles_mask",
    "/content/nnUNet_raw/Dataset001_Heart/imagesTs",
    "/content/nnUNet_raw/Dataset001_Heart/labelsTs"
)
```

6. Create dataset.json
```
import json, os

dataset = {
    "channel_names": {
        "0": "RGB"
    },
    "labels": {
        "background": 0,
        "heart_region": 1
    },
    "numTraining": 200,
    "file_ending": ".nii.gz"
}

with open("/content/nnUNet_raw/Dataset001_Heart/dataset.json", "w") as f:
    json.dump(dataset, f, indent=4)
```

7. Set Environment Variables for nnU-Net
```
import os
os.environ["nnUNet_raw"] = "/content/nnUNet_raw"
os.environ["nnUNet_preprocessed"] = "/content/nnUNet_preprocessed"
os.environ["nnUNet_results"] = "/content/nnUNet_results"
```

## Preprocessing & Verification
8️. Plan and Preprocess Dataset
```
!nnUNetv2_plan_and_preprocess -d 1 --verify_dataset_integrity
```


## Training
9️. Train 2D nnU-Net
```
!nnUNetv2_train 1 2d 0
```

## Note
```
nnU-Net automatically configures preprocessing, architecture, and training hyperparameters.
```
## Dataset Used
[FOCUS: Four-chamber Ultrasound Image Dataset for Fetal Cardiac Biometric Measurement](https://zenodo.org/records/14597550)
.
