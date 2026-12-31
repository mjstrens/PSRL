import unittest
from unittest.mock import patch

import numpy as np

from lite.build import build_page, source_files
from runtime import backend
from ui.numeric import PortableImage


class LiteProofTests(unittest.TestCase):
    def test_build_embeds_shared_source_and_pinned_runtime(self):
        page = build_page("entrypoint.py")
        self.assertIn("@gradio/lite@5.45.0/dist/lite.js", page)
        self.assertIn('name="ui/layout.py"', page)
        self.assertIn('name="runtime/backend.py"', page)
        self.assertIn('name="requirements.txt"', page)
        self.assertIn("navigator.serviceWorker.register", page)
        self.assertIn("gradio-file name=\"app.py\" entrypoint", page)
        self.assertIn("numpy", page)
        self.assertIn("matplotlib", page)
        self.assertIn("Pillow", page)
        requirements = page.split("<gradio-requirements>", 1)[1].split("</gradio-requirements>", 1)[0]
        self.assertNotIn("numba", requirements)
        self.assertIn("runtime/backend.py", [name for name, _ in source_files()])

    def test_numba_adapter_keeps_python_fallback(self):
        def kernel(value):
            return value + 1

        with patch.object(backend, "numba", None):
            self.assertIs(backend.njit(cache=True)(kernel), kernel)
            self.assertEqual(backend.njit(kernel)(2), 3)

    def test_lite_images_are_inline_instead_of_file_routes(self):
        image = PortableImage()
        values = np.zeros((2, 2, 3), dtype=np.uint8)
        with patch("ui.numeric.is_lite", return_value=True):
            result = image.postprocess(values)
        self.assertTrue(result.url.startswith("data:image/png;base64,"))
        self.assertIsNone(result.path)


if __name__ == "__main__":
    unittest.main()
