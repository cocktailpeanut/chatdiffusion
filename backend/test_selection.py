"""Pixel-preservation tests for region edits. No model or GPU required."""

import base64
import unittest
from io import BytesIO

from PIL import Image, ImageChops, ImageDraw

from selection import composite, context_box, read_selection


def brush(image):
    buf = BytesIO()
    image.save(buf, "PNG")
    return {"mask": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}


class SelectionTests(unittest.TestCase):
    size = (301, 147)

    def changed_pixels(self, selection):
        bounds, mask = read_selection(selection, self.size)
        crop = context_box(bounds, self.size)
        source = Image.new("RGB", self.size, "black")
        rendered = Image.new("RGB", (896, 896), "white")
        result = composite(source, rendered, crop, bounds, mask)
        self.assertEqual(result.size, self.size)
        return result.getchannel("R").point(lambda value: 255 if value else 0)

    def test_rectangle_at_image_edge(self):
        changed = self.changed_pixels(dict(x=230, y=100, width=71, height=47))
        self.assertEqual(changed.getbbox(), (230, 100, 301, 147))
        self.assertEqual(changed.getpixel((300, 146)), 255)

    def test_brush_preserves_holes_and_outside_pixels(self):
        paint = Image.new("RGBA", self.size)
        draw = ImageDraw.Draw(paint)
        draw.ellipse((10, 10, 126, 126), fill="white")
        draw.ellipse((55, 55, 75, 75), fill=(0, 0, 0, 0))
        changed = self.changed_pixels(brush(paint))
        self.assertIsNone(ImageChops.difference(changed, paint.getchannel("A")).getbbox())

    def test_bad_selections_fail_instead_of_editing_the_whole_image(self):
        for selection in [
            {}, dict(x=-1, y=0, width=10, height=10), dict(x=0, y=0, width=302, height=10),
            dict(x=0, y=0, width=0, height=1), {"mask": "data:image/png;base64,abc="},
            brush(Image.new("RGBA", self.size)), brush(Image.new("RGB", self.size)),
            brush(Image.new("RGBA", (300, 147), "white")),
        ]:
            with self.subTest(fields=list(selection)), self.assertRaises(ValueError):
                read_selection(selection, self.size)
