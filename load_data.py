from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import IMAGE_SIZE, BATCH_SIZE

DATASET_SPLIT_PATH = "dataset_split"

def creer_generateurs():
    print("[INFO] Création des générateurs de données...")

    # Augmentation pour le train (évite le surapprentissage)
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        zoom_range=0.05,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode="nearest"
    )

    # Validation et test : seulement normalisation
    val_aug = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_aug.flow_from_directory(
        f"{DATASET_SPLIT_PATH}/train",
        class_mode="binary",
        target_size=IMAGE_SIZE,
        color_mode="rgb",
        shuffle=True,
        batch_size=BATCH_SIZE
    )

    val_gen = val_aug.flow_from_directory(
        f"{DATASET_SPLIT_PATH}/val",
        class_mode="binary",
        target_size=IMAGE_SIZE,
        color_mode="rgb",
        shuffle=False,
        batch_size=BATCH_SIZE
    )

    test_gen = val_aug.flow_from_directory(
        f"{DATASET_SPLIT_PATH}/test",
        class_mode="binary",
        target_size=IMAGE_SIZE,
        color_mode="rgb",
        shuffle=False,
        batch_size=BATCH_SIZE
    )

    print(f"  → Train      : {train_gen.samples} images")
    print(f"  → Validation : {val_gen.samples} images")
    print(f"  → Test       : {test_gen.samples} images")

    return train_gen, val_gen, test_gen