"""Degradaciones para la clase 'indeterminada' (desenfoque, oscuridad, sobreexposición, pixelado, objeto encima).

Se usan SOLO sobre fotos de entrenamiento, durante el entrenamiento, para que el modelo aprenda
"mala calidad" y no solo las 42 fotos degradadas originales.
"""
import random

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def desenfoque(im, rng):
    return im.filter(ImageFilter.GaussianBlur(rng.uniform(6, 22)))


def oscuridad(im, rng):
    return ImageEnhance.Brightness(im).enhance(rng.uniform(0.04, 0.22))


def sobreexposicion(im, rng):
    return ImageEnhance.Brightness(im).enhance(rng.uniform(2.5, 6.0))


def pixelado(im, rng):
    n = rng.randint(6, 20)
    return im.resize((n, n), Image.BILINEAR).resize(im.size, Image.NEAREST)


def objeto_encima(im, rng):
    im = im.copy(); w, h = im.size; d = ImageDraw.Draw(im)
    g = rng.randint(15, 60); color = (g, g, g)
    if rng.random() < 0.5:   # banda horizontal
        a = rng.randint(0, int(h * 0.3)); d.rectangle([0, a, w, a + int(h * rng.uniform(0.4, 0.7))], fill=color)
    else:                    # banda vertical
        a = rng.randint(0, int(w * 0.3)); d.rectangle([a, 0, a + int(w * rng.uniform(0.4, 0.7)), h], fill=color)
    return im


FUNCIONES = [desenfoque, oscuridad, sobreexposicion, pixelado, objeto_encima]


def degradar(im: Image.Image, rng: random.Random) -> Image.Image:
    """Aplica 1 degradación (o 2 combinadas con prob. 0.25)."""
    fs = rng.sample(FUNCIONES, 2 if rng.random() < 0.25 else 1)
    for f in fs:
        im = f(im, rng)
    return im
