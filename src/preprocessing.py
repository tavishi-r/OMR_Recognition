"""Image conversion for registration and mark scoring."""
import numpy as np
from PIL import ImageOps


def oriented_grayscale(image):
    return np.ascontiguousarray(ImageOps.exif_transpose(image).convert("L"))


def grayscale_float(image):
    return np.asarray(image.convert("L"), dtype=np.float32)
