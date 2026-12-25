# data.py
# Loading, resizing, splitting and controlled degradation of the images
#
#   python src/data.py              # resize data/dataset.zip (Kvasir-SEG), run once
#   python src/data.py --external   # resize the second dataset (CVC-ClinicDB), run once


import argparse
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMAGE_SIZE, SETTINGS, WORK_SIZE, project_path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


# Loading: every image is RGB uint8 0-255, every mask is uint8 0/1


def decode_image(file_bytes, name):
    """Decode the bytes of an image file to RGB uint8."""
    image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not load image: {name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_mask(file_bytes, name, threshold=None):
    """Decode the bytes of a mask file to binary uint8 0/1 (1 where value > threshold)."""
    mask = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not load mask: {name}")
    if threshold is None:
        threshold = SETTINGS["ground_truth_threshold"]
    return (mask > threshold).astype(np.uint8)


def load_image(path):
    """Load an image file as RGB uint8."""
    return decode_image(Path(path).read_bytes(), path)


def load_ground_truth(path):
    """Load a ground-truth mask file as uint8 0/1."""
    return decode_mask(Path(path).read_bytes(), path)


def resize_image(image, size=IMAGE_SIZE):
    """Resize an image to (width, height) with area interpolation."""
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def resize_mask(mask, size=IMAGE_SIZE):
    """Resize a mask to (width, height); nearest neighbour keeps it binary."""
    return cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)


# Preparing the datasets: every image and mask is saved as a PNG of IMAGE_SIZE


def save_image(image, path):
    """Resize an RGB image and save it as PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(resize_image(image), cv2.COLOR_RGB2BGR))


def save_mask(mask, path):
    """Resize a 0/1 mask and save it as a 0/255 PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), resize_mask(mask) * 255)


def resize_dataset():
    """Read dataset.zip (Kvasir-SEG) and save every image and mask at IMAGE_SIZE."""
    images_dir, masks_dir = project_path("images"), project_path("masks")
    counts = {"images": 0, "masks": 0}
    with zipfile.ZipFile(project_path("dataset_zip")) as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            folder = path.parent.name.lower()
            if folder == "images":
                save_image(decode_image(archive.read(name), name),
                           images_dir / f"{path.stem}.png")
            elif folder == "masks":
                save_mask(decode_mask(archive.read(name), name),
                          masks_dir / f"{path.stem}.png")
            else:
                continue
            counts[folder] += 1
    return counts


def prepare_external_dataset():
    """
    Resize the second dataset (CVC-ClinicDB) exactly like Kvasir-SEG. It is only used
    for evaluation: no setting or model is changed for it.
    """
    external = SETTINGS["external"]
    source = project_path("external_source")
    images_dir, masks_dir = project_path("external_images"), project_path("external_masks")
    images = sorted((source / external["image_folder"]).glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No images in {source}. See data/README.md")
    for image_path in images:
        mask_path = source / external["mask_folder"] / image_path.name
        # Some masks have gray edges, so they are thresholded before resizing
        mask = decode_mask(mask_path.read_bytes(), mask_path, external["mask_threshold"])
        name = f"cvc_{int(image_path.stem):03d}.png"
        save_image(load_image(image_path), images_dir / name)
        save_mask(mask, masks_dir / name)
    return len(images)


def get_image_mask_pairs(images_dir=None, masks_dir=None, command="python src/data.py"):
    """Return sorted (image path, mask path) pairs of a resized dataset (Kvasir-SEG)."""
    images_dir = images_dir or project_path("images")
    masks_dir = masks_dir or project_path("masks")
    pairs = [
        (image, masks_dir / image.name)
        for image in sorted(images_dir.glob("*.png"))
        if (masks_dir / image.name).exists()
    ]
    if not pairs:
        raise FileNotFoundError(f"No resized images found. Run: {command}")
    return pairs


def get_external_pairs():
    """Return the (image path, mask path) pairs of the second dataset."""
    return get_image_mask_pairs(
        project_path("external_images"), project_path("external_masks"),
        "python src/data.py --external",
    )


# Splitting: dev 70 % / test 30 %; D and F divide dev again into train / val


def split_dev_test():
    """Return the fixed (development, test) pairs used by every pipeline."""
    split = SETTINGS["split"]
    return train_test_split(
        get_image_mask_pairs(), test_size=split["test_fraction"],
        random_state=split["seed"],
    )


def image_fingerprints(pairs):
    """Return one zero-mean, unit-length 32x32 gray thumbnail (row) per image."""
    rows = []
    for image_path, _ in pairs:
        gray = cv2.cvtColor(load_image(image_path), cv2.COLOR_RGB2GRAY)
        row = resize_image(gray, (32, 32)).astype(np.float64).ravel()
        row -= row.mean()
        rows.append(row / max(np.linalg.norm(row), 1e-12))
    return np.array(rows)


def drop_near_duplicates(pairs, reference_pairs):
    """Remove every image that is almost identical to a reference image."""
    similarity = image_fingerprints(pairs) @ image_fingerprints(reference_pairs).T
    limit = SETTINGS["split"]["duplicate_similarity"]
    return [pair for pair, row in zip(pairs, similarity) if row.max() <= limit]


def split_train_val():
    """
    Divide the development set into (train, val) pairs for Pipelines D and F.
    To avoid leakage, development images that copy a test image are dropped first,
    then training images that copy a validation image.
    """
    dev_pairs, test_pairs = split_dev_test()
    split = SETTINGS["split"]
    train_pairs, val_pairs = train_test_split(
        drop_near_duplicates(dev_pairs, test_pairs),
        test_size=split["val_fraction"], random_state=split["seed"],
    )
    return drop_near_duplicates(train_pairs, val_pairs), val_pairs


def load_work_arrays(pairs):
    """Load images (N,H,W,3 uint8) and masks (N,H,W uint8 0/1) at WORK_SIZE."""
    images = [resize_image(load_image(image), WORK_SIZE) for image, _ in pairs]
    masks = [resize_mask(load_ground_truth(mask), WORK_SIZE) for _, mask in pairs]
    return np.stack(images), np.stack(masks)


# Controlled degradation (fixed random seed)


def add_gaussian_noise(image, rng, sigma=25):
    """Add zero-mean Gaussian noise: g = f + n."""
    noise = rng.normal(0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, rng, amount=0.05):
    """Turn a fraction of the pixels white (first half) or black (second half)."""
    noisy = image.copy()
    height, width = image.shape[:2]
    count = int(amount * height * width)
    positions = rng.choice(height * width, size=count, replace=False)
    flat = noisy.reshape(height * width, -1)
    flat[positions[:count // 2]] = 255
    flat[positions[count // 2:]] = 0
    return noisy


def add_speckle_noise(image, rng, sigma=0.1):
    """Add multiplicative noise: g = f + f * n."""
    values = image.astype(np.float32)
    noisy = values + values * rng.normal(0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_poisson_noise(image, rng, levels=255):
    """Replace every pixel by a Poisson count; fewer levels give more noise."""
    noisy = rng.poisson(image.astype(np.float32) / 255.0 * levels) / levels
    return np.clip(noisy * 255, 0, 255).astype(np.uint8)


def degrade_image(image, noise_type="gaussian", level="medium", seed=42):
    """
    Return a degraded copy of an image.
    noise_type: gaussian, salt_pepper, speckle, poisson or blur; level: low, medium or
    high. The strength of every level is in configs/settings.json.
    """
    levels = SETTINGS["degradation"]
    if noise_type not in levels or level not in levels[noise_type]:
        raise ValueError(f"Unknown degradation: {noise_type}, {level}")
    strength = levels[noise_type][level]
    if noise_type == "blur":
        return cv2.GaussianBlur(image, (strength, strength), 0)
    add_noise = {
        "gaussian": add_gaussian_noise,
        "salt_pepper": add_salt_pepper_noise,
        "speckle": add_speckle_noise,
        "poisson": add_poisson_noise,
    }[noise_type]
    return add_noise(image, np.random.default_rng(seed), strength)


def main():
    """Resize a dataset and print its size."""
    parser = argparse.ArgumentParser(description="Prepare the datasets")
    parser.add_argument("--external", action="store_true",
                        help="prepare the second dataset (CVC-ClinicDB) instead")
    if parser.parse_args().external:
        count = prepare_external_dataset()
        print(f"Saved {count} images and masks of {SETTINGS['external']['name']}")
        return
    counts = resize_dataset()
    print(f"Saved {counts['images']} images and {counts['masks']} masks")
    dev_pairs, test_pairs = split_dev_test()
    train_pairs, val_pairs = split_train_val()
    print(f"Development: {len(dev_pairs)} (train {len(train_pairs)}, "
          f"val {len(val_pairs)}) | test: {len(test_pairs)}")


if __name__ == "__main__":
    main()
