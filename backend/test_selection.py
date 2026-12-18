"""Pixel-preservation tests for region edits. No model or GPU required."""

import base64
import unittest
from io import BytesIO

from PIL import Image, ImageChops, ImageDraw

from selection import composite, context_box, read_selection, sampling_mask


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

    def test_edge_selection_keeps_the_center_of_the_render_in_the_target(self):
        bounds = (2085, 26, 2688, 428)
        crop = context_box(bounds, (2688, 1536))
        left, top, right, bottom = crop
        self.assertEqual((top, right), (0, 2688))
        self.assertLess(left, bounds[0])
        self.assertGreater(bottom, bounds[3])
        self.assertGreater((left + right) / 2, bounds[0])
        self.assertLess((top + bottom) / 2, bounds[3])
        grid = sampling_mask(crop, bounds, None, (48, 64))
        self.assertEqual(tuple(grid.shape), (1, 48, 64))
        self.assertEqual(grid[0, 24, 32].item(), 1)
        self.assertEqual(grid[0, 24, -1].item(), 1)
        self.assertEqual(grid[0, -1, -1].item(), 0)
        self.assertEqual(grid[0, 24, 0].item(), 0)

    def test_sampler_sees_brush_shape_including_thin_strokes(self):
        paint = Image.new("RGBA", (320, 192))
        draw = ImageDraw.Draw(paint)
        draw.rectangle((144, 48, 207, 111), fill="white")
        draw.rectangle((160, 64, 191, 95), fill=(0, 0, 0, 0))
        draw.line((208, 50, 271, 50), fill="white")
        bounds, mask = read_selection(brush(paint), paint.size)
        grid = sampling_mask((128, 32, 288, 128), bounds, mask, (6, 10))[0]
        self.assertEqual(grid[1].tolist(), [0, 1, 1, 1, 1, 1, 1, 1, 1, 0])
        self.assertEqual(grid[2].tolist(), [0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(grid[0].sum().item(), 0)
        self.assertEqual(grid[-1].sum().item(), 0)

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
