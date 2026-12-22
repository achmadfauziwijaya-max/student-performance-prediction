import numpy as np
from PIL import Image, ImageOps

def gambar_ke_vektor(sumber):
    im = ImageOps.exif_transpose(Image.open(sumber)).convert("L").resize((64, 64))
    return np.asarray(ImageOps.autocontrast(im), dtype=np.float32).ravel() / 255
