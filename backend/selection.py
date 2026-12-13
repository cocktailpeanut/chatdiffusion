"""Source-pixel selections for local edits with the reference renderer."""

import base64
from io import BytesIO

from PIL import Image, ImageChops, ImageFilter


def read_selection(selection, size):
    """Return the exact source bounds and an optional brush mask within them."""
    if not isinstance(selection, dict):
        raise ValueError("Select a rectangle or paint a region on the image.")
    width, height = size
    if width * height > 4096**2:
        raise ValueError("Region editing supports source images up to 16 megapixels.")
    if set(selection) == {"mask"}:
        uri = selection["mask"]
        prefix = "data:image/png;base64,"
        if not isinstance(uri, str) or not uri.startswith(prefix) or len(uri) > 950000:
            raise ValueError("Use a PNG brush mask under 950 KB.")
        try:
            data = base64.b64decode(uri[len(prefix):], validate=True)
            with Image.open(BytesIO(data), formats=["PNG"]) as image:
                if image.size != size or "A" not in image.getbands():
                    raise ValueError()
                mask = image.getchannel("A")
        except (OSError, ValueError, Image.DecompressionBombError) as err:
            raise ValueError("Use a transparent PNG mask matching the source dimensions.") from err
        bounds = mask.getbbox()
        if not bounds:
            raise ValueError("Paint an area to edit first.")
        return bounds, mask.crop(bounds)
    return rectangle_bounds(selection, size), None


def rectangle_bounds(selection, size):
    """Validate an exact rectangle for editing or expanding a source."""
    if not isinstance(selection, dict) or set(selection) != {"x", "y", "width", "height"}:
        raise ValueError("Select a rectangle with x, y, width and height.")
    if any(type(v) is not int for v in selection.values()):
        raise ValueError("Specify the selection in whole source pixels.")
    width, height = size
    x, y, w, h = (selection[k] for k in ("x", "y", "width", "height"))
    if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
        raise ValueError("The selection must be inside the source image.")
    return x, y, x + w, y + h


def context_box(bounds, size):
    # Include nearby edges and lighting, shifting the crop inward at borders.
    x, y, right, bottom = bounds
    margin = max(48, max(right - x, bottom - y) // 2)

    def span(start, end, limit):
        length = min(limit, end - start + 2 * margin)
        start = max(0, min(limit - length, start - margin))
        return start, start + length

    left, right = span(x, right, size[0])
    top, bottom = span(y, bottom, size[1])
    return left, top, right, bottom


def composite(source, rendered, crop, bounds, mask):
    """Map the rendered crop back to the original, feathering inward only."""
    x, y, right, bottom = bounds
    left, top, r, b = crop
    patch = rendered.resize((r - left, b - top), Image.Resampling.LANCZOS)
    patch = patch.crop((x - left, y - top, right - left, bottom - top))
    if mask is None:
        mask = Image.new("L", patch.size, 255)
    radius = min(8, min(patch.size) // 24)
    if radius:
        # Extend only up to real image edges, where there is no seam to hide.
        padded = Image.new("L", (r - left, b - top))
        padded.paste(mask, (x - left, y - top))
        soft = padded.filter(ImageFilter.GaussianBlur(radius)).crop(
            (x - left, y - top, right - left, bottom - top))
        mask = ImageChops.multiply(mask, soft)
    source.paste(patch, (x, y), mask)
    return source
