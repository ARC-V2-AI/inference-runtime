from __future__ import annotations

import base64
import hashlib
import unittest

from arc_v2_inference_runtime.engine.content_processing import (
    available_content_processors,
    process_content,
)
from arc_v2_inference_runtime.types import ContentProcessRequest


class ContentFileProcessingTests(unittest.TestCase):
    def test_python_file_is_preserved_and_hashed(self):
        raw = b"def calculate(value):\n    return value * 2\n"
        request = ContentProcessRequest(
            file_base64=base64.b64encode(raw).decode("ascii"),
            filename="calculator.py",
            compression_level=5,
        )
        result = process_content(request)
        self.assertEqual(result.content, raw.decode("utf-8"))
        self.assertEqual(result.detected_type, "code")
        self.assertEqual(result.processor, "verbatim")
        self.assertEqual(result.source_sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(result.source_size_bytes, len(raw))
        self.assertTrue(result.source_required_for_recovery)

    def test_csv_rows_are_retained_without_deduplication(self):
        source = "name,value\nA,1\nA,1\n"
        result = process_content(
            ContentProcessRequest(
                content=source,
                content_type="csv",
                compression_level=1,
            )
        )
        self.assertEqual(result.detected_type, "csv")
        self.assertEqual(result.processor, "python-csv")
        self.assertEqual(result.content.count("A,1"), 2)

    def test_uploaded_text_is_detected_without_manual_type(self):
        raw = b"# Notes\n\nKeep this paragraph."
        result = process_content(
            ContentProcessRequest(
                file_base64=base64.b64encode(raw).decode("ascii"),
                filename="notes.md",
                compression_level=0,
            )
        )
        self.assertEqual(result.detected_type, "markdown")
        self.assertEqual(result.content, raw.decode("utf-8"))
        self.assertEqual(result.source_sha256, hashlib.sha256(raw).hexdigest())

    def test_utf8_bom_is_preserved_at_level_zero(self):
        raw = b"\\xef\\xbb\\xbf# Heading\\r\\n"
        result = process_content(
            ContentProcessRequest(
                file_base64=base64.b64encode(raw).decode("ascii"),
                filename="notes.md",
                compression_level=0,
            )
        )
        self.assertTrue(result.content.startswith("\\ufeff"))
        self.assertEqual(result.source_sha256, hashlib.sha256(raw).hexdigest())

    def test_extracted_text_limit_is_rejected_without_truncating_source(self):
        raw = ("a" * 1_000_001).encode("utf-8")
        with self.assertRaises(ValueError):
            process_content(
                ContentProcessRequest(
                    file_base64=base64.b64encode(raw).decode("ascii"),
                    filename="large.txt",
                )
            )

    def test_false_pdf_extension_is_not_trusted(self):
        raw = b"not a pdf document"
        result = process_content(
            ContentProcessRequest(
                file_base64=base64.b64encode(raw).decode("ascii"),
                filename="report.pdf",
            )
        )
        self.assertFalse(result.supported)
        self.assertEqual(result.detected_type, "unsupported")

    def test_mime_and_extension_do_not_override_binary_signature(self):
        raw = b"not an mp3 file"
        result = process_content(
            ContentProcessRequest(
                file_base64=base64.b64encode(raw).decode("ascii"),
                filename="voice.mp3",
                mime_type="audio/mpeg",
            )
        )
        self.assertFalse(result.supported)
        self.assertEqual(result.detected_type, "unsupported")

    def test_invalid_base64_is_rejected(self):
        with self.assertRaises(ValueError):
            process_content(ContentProcessRequest(file_base64="not-base64!"))

    def test_capability_report_is_truthful(self):
        capabilities = available_content_processors()
        self.assertTrue(capabilities["text"]["available"])
        self.assertTrue(capabilities["code"]["available"])
        self.assertIn("pdf", capabilities)
        self.assertIn("ocr", capabilities)


if __name__ == "__main__":
    unittest.main()
