import os
from PIL import Image

DATASET_PATH = "data/drone_dataset/FOREST_FIRE_SMOKE_AND_NON_FIRE_DATASET"

def clean_folder(folder):
    for root, dirs, files in os.walk(folder):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                img = Image.open(file_path)
                img.verify()  # verify image
            except:
                print("Removing bad file:", file_path)
                os.remove(file_path)

print("Cleaning dataset...")

clean_folder(DATASET_PATH)

print("Done cleaning!")