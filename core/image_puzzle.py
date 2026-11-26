from __future__ import annotations

from pathlib import Path

from PIL import Image

from core.models import MAX_PUZZLE_SIZE, MIN_PUZZLE_SIZE


def load_1bit_image_grid(path: str | Path) -> list[list[int]]:
    image_path = Path(path)
    try:
        with Image.open(image_path) as source:
            width, height = source.size
            if not (MIN_PUZZLE_SIZE <= height <= MAX_PUZZLE_SIZE):
                raise ValueError(
                    f"Image height must be between {MIN_PUZZLE_SIZE} and "
                    f"{MAX_PUZZLE_SIZE} pixels."
                )
            if not (MIN_PUZZLE_SIZE <= width <= MAX_PUZZLE_SIZE):
                raise ValueError(
                    f"Image width must be between {MIN_PUZZLE_SIZE} and "
                    f"{MAX_PUZZLE_SIZE} pixels."
                )

            if "A" in source.mode:
                background = Image.new("RGB", source.size, "white")
                background.paste(source.convert("RGBA"), mask=source.getchannel("A"))
                grayscale = background.convert("L")
            else:
                grayscale = source.convert("RGB").convert("L")

            pixels = grayscale.load()
            return [
                [1 if pixels[column, row] < 128 else 0 for column in range(width)]
                for row in range(height)
            ]
    except (OSError, ValueError) as error:
        if isinstance(error, ValueError):
            raise
        raise ValueError(f"Could not read image: {error}") from error
