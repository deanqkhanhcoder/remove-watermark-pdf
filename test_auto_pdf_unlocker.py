"""Regression checks: python -m unittest -v test_auto_pdf_unlocker."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pikepdf
import pymupdf
import numpy as np
from PIL import Image, ImageDraw

import auto_pdf_unlocker as tool


class ScanWatermarkTests(unittest.TestCase):
    def setUp(self):
        output = patch("sys.stdout", new_callable=io.StringIO)
        output.start()
        self.addCleanup(output.stop)

    def test_ocr_variants_and_five_occurrences(self):
        words = [
            (0, 0, 110, 15, "Ta1L1eu0nTh1.Gr0up", 0, 0, 0),
            (200, 0, 310, 15, "https://TaiLieuOnThi.Net", 0, 0, 1),
            (0, 900, 110, 915, "Tài Liệu Ôn Thi Group", 1, 0, 0),
            (200, 900, 310, 915, "www.TaiLieuOnThi.Net", 1, 0, 1),
            (0, 500, 110, 515, "TAILIEUQNTHI.NET", 2, 0, 0),
        ]
        found = tool._ocr_line_matches(words, 90)
        self.assertEqual(len(found), 5)
        self.assertEqual(len({item["bbox"] for item in found}), 5)

    def test_no_cross_line_matches_or_generic_document_text(self):
        words = [
            (0, 0, 100, 15, "Tài Liệu Ôn", 0, 0, 0),
            (0, 20, 100, 35, "Thi Group", 0, 1, 0),
            (0, 40, 100, 55, "Tài liệu ôn tập lượng giác", 1, 0, 0),
        ]
        self.assertEqual(tool._ocr_line_matches(words, 90), [])

    def test_scan_detection_uses_union_and_all_pages(self):
        with pymupdf.open() as doc:
            image = pymupdf.Pixmap(pymupdf.csRGB, 10, 10, bytes([255] * 300), False)
            page = doc.new_page(width=200, height=300)
            page.insert_image(pymupdf.Rect(0, 0, 100, 300), pixmap=image)
            page.insert_image(pymupdf.Rect(100, 0, 200, 300), pixmap=image)
            page = doc.new_page(width=200, height=300)
            for _ in range(10):
                page.insert_image(pymupdf.Rect(0, 0, 20, 30), pixmap=image)
            page = doc.new_page(width=200, height=300)
            page.insert_image(page.rect, pixmap=image)
            page.insert_text((20, 40), "Native content")
            doc.new_page(width=200, height=300)
            self.assertEqual(tool.scan_page_indexes(doc), [0])

    def test_mask_rejects_equation_overlap_and_nonuniform_background(self):
        image = Image.new("RGB", (300, 120), "white")
        draw = ImageDraw.Draw(image)
        draw.text((20, 40), "TAILIEUONTHI.NET", fill=(220, 220, 220))
        bbox = draw.textbbox((20, 40), "TAILIEUONTHI.NET")
        candidate = {
            "text": "TAILIEUONTHI.NET",
            "score": 100,
            "region": "body",
            "passes": {"full", "contrast"},
            "ocr_bbox": bbox,
            "matrix": [[1, 0, 0], [0, 1, 0]],
        }
        mask, _, _ = tool._safe_watermark_mask(image, candidate, [], tool.Config())
        self.assertIsNotNone(mask)
        self.assertTrue(mask.any())
        self.assertFalse(mask[0, 0])
        overlap = image.copy()
        ImageDraw.Draw(overlap).text((40, 40), "x=8cos", fill="black")
        mask, _, _ = tool._safe_watermark_mask(overlap, candidate, [], tool.Config())
        self.assertIsNone(mask)
        boundary = image.copy()
        ImageDraw.Draw(boundary).rectangle((55, 0, 299, 119), fill=(255, 244, 200))
        mask, _, _ = tool._safe_watermark_mask(boundary, candidate, [], tool.Config())
        self.assertIsNone(mask)

    def test_mask_requires_consensus_and_rejects_formula_token(self):
        image = Image.new("RGB", (200, 100), "white")
        candidate = {
            "text": "TAILIEUONTHI.NET",
            "score": 100,
            "region": "header",
            "passes": {"full"},
            "ocr_bbox": (20, 20, 150, 50),
            "matrix": [[1, 0, 0], [0, 1, 0]],
        }
        self.assertIsNone(
            tool._safe_watermark_mask(image, candidate, [], tool.Config())[0]
        )
        candidate.update(passes={"full", "contrast"}, text="TAILIEUONTHI.NET +")
        self.assertIsNone(
            tool._safe_watermark_mask(image, candidate, [], tool.Config())[0]
        )

    def test_scan_missing_runtime_keeps_original(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "scan.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page(width=100, height=100)
                pixmap = pymupdf.Pixmap(
                    pymupdf.csRGB, 10, 10, bytes([255] * 300), False
                )
                page.insert_image(page.rect, pixmap=pixmap)
                doc.save(source)
            original_hash = hashlib.sha256(source.read_bytes()).digest()
            result = tool.process_pdf(
                source, tool.Config(tessdata=str(Path(directory) / "missing"))
            )
            self.assertEqual(result.status, "failed")
            self.assertEqual(
                hashlib.sha256(source.read_bytes()).digest(), original_hash
            )
            self.assertEqual(list(Path(directory).iterdir()), [source])

    def test_review_does_not_replace_original_or_get_rediscovered(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "scan.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page(width=100, height=100)
                pixmap = pymupdf.Pixmap(
                    pymupdf.csRGB, 10, 10, bytes([255] * 300), False
                )
                page.insert_image(page.rect, pixmap=pixmap)
                doc.save(source)
            original_hash = hashlib.sha256(source.read_bytes()).digest()

            def review_scan(input_path, output_path, config, indexes, scratch):
                shutil.copy2(input_path, output_path)
                return {"clean": False, "removed": 2, "remaining": 1}

            with patch.object(tool, "process_scan_pdf", side_effect=review_scan):
                result = tool.process_pdf(source, tool.Config())
            self.assertEqual(result.status, "review")
            self.assertEqual(
                hashlib.sha256(source.read_bytes()).digest(), original_hash
            )
            self.assertTrue((Path(directory) / "scan.__review__.pdf").is_file())
            self.assertEqual(tool.discover_pdfs(Path(directory)), [source])

    def test_native_overlap_keeps_content_and_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "native.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((50, 100), "x = 8 cos(10t + 3)", fontsize=14)
                page.insert_text(
                    (50, 100), "TAILIEUONTHI.NET", fontsize=14, color=(0.85, 0.85, 0.85)
                )
                doc.save(source)
                matches = tool.find_watermark_spans(doc, 90, report_pages=False)
                expected = tool._expected_inventory(doc, matches)
            result = tool.process_pdf(source, tool.Config())
            self.assertEqual(result.status, "success")
            tool.validate_pdf(source, 1, 90, True, expected)

    def test_image_content_with_text_watermark_skips_ocr(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "image_content_text_wm.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page(width=300, height=400)
                image = pymupdf.Pixmap(pymupdf.csRGB, 10, 10, bytes([255] * 300), False)
                page.insert_image(page.rect, pixmap=image)
                page.insert_text((20, 30), "TAILIEUONTHI.NET", fontsize=14)
                doc.save(source)
            with pymupdf.open(source) as doc:
                self.assertEqual(tool.scan_page_indexes(doc), [])
            with patch.object(
                tool,
                "process_scan_pdf",
                side_effect=AssertionError("OCR không được gọi khi watermark ở text"),
            ):
                result = tool.process_pdf(source, tool.Config())
            self.assertEqual(result.status, "success")
            self.assertEqual(result.watermarks_removed, 1)
            self.assertEqual(result.ocr_pages, 0)
            with pymupdf.open(source) as doc:
                self.assertEqual(doc.page_count, 1)
                self.assertEqual(tool.find_watermark_spans(doc, 90, report_pages=False), [])

    def test_quickpdf_original_image_recovery_skips_ocr(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "quickpdf.pdf"
            with pikepdf.new() as pdf:
                page = pdf.add_blank_page(page_size=(600, 800))
                wm_stream = pikepdf.Stream(pdf, bytes([128] * (600 * 800 * 3)))
                wm_stream["/Type"] = pikepdf.Name("/XObject")
                wm_stream["/Subtype"] = pikepdf.Name("/Image")
                wm_stream["/Width"] = 600
                wm_stream["/Height"] = 800
                wm_stream["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
                wm_stream["/BitsPerComponent"] = 8

                clean_stream = pikepdf.Stream(pdf, bytes([255] * (600 * 800 * 3)))
                clean_stream["/Type"] = pikepdf.Name("/XObject")
                clean_stream["/Subtype"] = pikepdf.Name("/Image")
                clean_stream["/Width"] = 600
                clean_stream["/Height"] = 800
                clean_stream["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
                clean_stream["/BitsPerComponent"] = 8

                page["/Resources"] = pikepdf.Dictionary(
                    XObject=pikepdf.Dictionary(
                        {
                            "/QuickPDFIm1234": wm_stream,
                            "/orig-clean-img": clean_stream,
                        }
                    ),
                    Font=pikepdf.Dictionary(
                        {"/QuickPDFFabcd": pikepdf.Dictionary(Type=pikepdf.Name("/Font"))}
                    ),
                )
                page.Contents = pdf.make_stream(
                    b"q\n600 0 0 800 0 0 cm\n/QuickPDFIm1234 Do\nQ\n"
                )
                page["/Annots"] = pikepdf.Array(
                    [
                        pikepdf.Dictionary(
                            Subtype=pikepdf.Name("/Link"),
                            Rect=pikepdf.Array([0, 0, 100, 20]),
                            A=pikepdf.Dictionary(
                                S=pikepdf.Name("/URI"),
                                URI=pikepdf.String("https://TaiLieuOnThi.Net"),
                            ),
                        ),
                        pikepdf.Dictionary(
                            Subtype=pikepdf.Name("/Link"),
                            Rect=pikepdf.Array([0, 30, 100, 50]),
                            A=pikepdf.Dictionary(
                                S=pikepdf.Name("/URI"),
                                URI=pikepdf.String("https://example.com"),
                            ),
                        ),
                    ]
                )
                pdf.docinfo["/Author"] = "https://tailieuonthi.net"
                pdf.save(source)

            with patch.object(
                tool,
                "process_scan_pdf",
                side_effect=AssertionError("Không được gọi OCR khi có ảnh gốc sạch"),
            ):
                result = tool.process_pdf(source, tool.Config(create_backup=False))

            self.assertEqual(result.status, "success")
            self.assertEqual(result.ocr_pages, 0)
            self.assertEqual(result.watermarks_removed, 1)
            with pikepdf.open(source) as pdf:
                page = pdf.pages[0]
                xobjs = page["/Resources"]["/XObject"]
                self.assertNotIn("/QuickPDFIm1234", xobjs)
                self.assertIn("/orig-clean-img", xobjs)
                self.assertNotIn("/Font", page["/Resources"])
                self.assertEqual(len(page["/Annots"]), 1)
                self.assertEqual(str(page["/Annots"][0]["/A"]["/URI"]), "https://example.com")
                self.assertNotIn("/Author", pdf.docinfo)

    def test_quickpdf_recovery_ignores_small_or_non_matching_xobjects(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "quickpdf_no_orig.pdf"
            with pikepdf.new() as pdf:
                page = pdf.add_blank_page(page_size=(600, 800))
                wm_stream = pikepdf.Stream(pdf, bytes([128] * (600 * 800 * 3)))
                wm_stream["/Subtype"] = pikepdf.Name("/Image")
                wm_stream["/Width"] = 600
                wm_stream["/Height"] = 800
                wm_stream["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
                wm_stream["/BitsPerComponent"] = 8

                banner = pikepdf.Stream(pdf, bytes([255] * (600 * 30 * 3)))
                banner["/Subtype"] = pikepdf.Name("/Image")
                banner["/Width"] = 600
                banner["/Height"] = 30
                banner["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
                banner["/BitsPerComponent"] = 8

                page["/Resources"] = pikepdf.Dictionary(
                    XObject=pikepdf.Dictionary(
                        {"/QuickPDFIm1234": wm_stream, "/Image5": banner}
                    )
                )
                page.Contents = pdf.make_stream(
                    b"q\n600 0 0 800 0 0 cm\n/QuickPDFIm1234 Do\nQ\n"
                )
                pdf.save(source)

            self.assertEqual(tool.find_recoverable_quickpdf_pages(source), [])

    def test_scan_config_validation(self):
        for kwargs in (
            {"ocr_dpi": 0},
            {"ocr_regions": "body"},
            {"margin_fraction": 0.5},
            {"expected_watermarks": (-1, 2, 1)},
            {"workers": 0},
            {"workers": 33},
        ):
            with self.assertRaises(ValueError):
                tool.Config(**kwargs)

    def test_cache_checks_source_output_settings_and_language_data(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, output = folder / "scan.pdf", folder / "scan.__review__.pdf"
            with pymupdf.open() as doc:
                doc.new_page()
                doc.save(source)
            shutil.copy2(source, output)
            for language in ("vie", "eng"):
                (folder / f"{language}.traineddata").write_bytes(
                    b"test language fingerprint"
                )
            config = tool.Config(tessdata=str(folder))
            report = {
                "clean": False,
                "remaining": 1,
                "ocr_pages": 1,
                "pages": [{"pixels_preserved": True}],
                "output": str(output),
                "cache": {
                    "fingerprint": tool._cache_fingerprint(config),
                    "input_sha256": tool._file_hash(source),
                    "output_sha256": tool._file_hash(output),
                },
            }
            source.with_name(source.name + ".watermark-report.json").write_text(
                json.dumps(report)
            )
            with patch.object(
                tool,
                "unlock_to_source",
                side_effect=AssertionError("Không được OCR lại"),
            ):
                result = tool.process_pdf(source, config)
            self.assertEqual(
                (result.cached_pages, result.ocr_pages, result.status), (1, 0, "review")
            )
            self.assertIsNotNone(
                tool._cached_pdf_result(source, tool.replace(config, workers=1))
            )
            for changed in (
                tool.replace(config, ocr_dpi=200),
                tool.replace(config, use_cache=False),
            ):
                self.assertIsNone(tool._cached_pdf_result(source, changed))
            report_path = source.with_name(source.name + ".watermark-report.json")
            for pages in ([], [None], [{"pixels_preserved": "false"}]):
                report_path.write_text(json.dumps({**report, "pages": pages}))
                self.assertIsNone(tool._cached_pdf_result(source, config))
            report_path.write_text(json.dumps(report))
            output.write_bytes(b"changed result")
            self.assertIsNone(tool._cached_pdf_result(source, config))
            shutil.copy2(source, output)
            source.write_bytes(source.read_bytes() + b"\n")
            self.assertIsNone(tool._cached_pdf_result(source, config))
            shutil.copy2(output, source)
            (folder / "vie.traineddata").write_bytes(b"changed model")
            self.assertIsNone(tool._cached_pdf_result(source, config))

    def test_reused_ocr_requires_saved_pixels_to_match_first(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, output = folder / "source.pdf", folder / "output.pdf"
            config = tool.Config(ocr_dpi=72, workers=1)
            with pymupdf.open() as doc:
                page = doc.new_page(width=100, height=100)
                pixmap = page.get_pixmap(dpi=72)
                original = np.frombuffer(pixmap.samples, dtype="uint8").reshape(
                    100, 100, 3
                )
                doc.save(source)
                page.draw_rect(pymupdf.Rect(10, 10, 20, 20), fill=(0, 0, 0))
                doc.save(output)
            for name, data in (
                ("before", original),
                ("expected", original),
                ("mask", np.zeros((100, 100), dtype=bool)),
            ):
                np.save(folder / f"{name}-0.npy", data, allow_pickle=False)
            with patch.object(tool, "_detect_image_watermarks") as detect:
                with self.assertRaisesRegex(ValueError, "Pixel ngoài watermark"):
                    tool._verify_scan_page((source, output, 0, config, folder, []))
                detect.assert_not_called()
                shutil.copy2(source, output)
                detect.return_value = ([], [])
                self.assertEqual(
                    tool._verify_scan_page((source, output, 0, config, folder, [])),
                    (0, []),
                )
                self.assertEqual(
                    detect.call_args.kwargs, {"full_page": True, "words": []}
                )

    @unittest.skipUnless(
        (Path(tool.__file__).parent / "tessdata" / "vie.traineddata").is_file(),
        "Cần tessdata để kiểm thử OCR thực tế",
    )
    def test_parallel_mixed_pages_and_clean_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "mixed.pdf"
            with pymupdf.open() as document:
                white = pymupdf.Pixmap(pymupdf.csRGB, 10, 10, bytes([255] * 300), False)
                for index in range(3):
                    page = document.new_page(width=120, height=120)
                    if index == 1:
                        page.insert_text((10, 60), "x = 8 cos(t)")
                    else:
                        page.insert_image(page.rect, pixmap=white)
                document.save(source)
                before = [page.get_pixmap(dpi=72).samples for page in document]
                glyphs = tool._character_inventory(document)
            config = tool.Config(workers=2, ocr_dpi=72, expected_watermarks=(0, 0, 0))
            result = tool.process_pdf(source, config)
            self.assertEqual(result.status, "success", sys.stdout.getvalue())
            self.assertEqual(result.ocr_pages, 2)
            with pymupdf.open(source) as document:
                self.assertEqual(
                    [page.get_pixmap(dpi=72).samples for page in document], before
                )
                self.assertEqual(tool._character_inventory(document), glyphs)
            report = json.loads(
                source.with_name(source.name + ".watermark-report.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual([page["page"] for page in report["pages"]], [1, 3])
            self.assertTrue(all(page["pixels_preserved"] for page in report["pages"]))
            self.assertEqual(report["workers"], 2)
            with patch.object(
                tool, "unlock_to_source", side_effect=AssertionError("Không OCR lại")
            ):
                cached = tool.process_pdf(source, config)
            self.assertEqual(
                (cached.status, cached.ocr_pages, cached.cached_pages),
                ("skipped", 0, 2),
            )

    @unittest.skipUnless(
        (Path(tool.__file__).parent / "tessdata" / "vie.traineddata").is_file(),
        "Cần tessdata để kiểm thử OCR thực tế",
    )
    def test_full_scan_ocr_removes_five_isolated_watermarks(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "five.pdf"
            with pymupdf.open() as native, pymupdf.open() as scan:
                page = native.new_page(width=600, height=800)
                for position, text in (
                    ((30, 35), "Tai Lieu On Thi Group"),
                    ((320, 35), "https://TaiLieuOnThi.Net"),
                    ((30, 770), "Tai Lieu On Thi Group"),
                    ((320, 770), "https://TaiLieuOnThi.Net"),
                    ((280, 500), "TAILIEUONTHI.NET"),
                ):
                    page.insert_text(position, text, fontsize=14, color=(0.8, 0.8, 0.8))
                page.insert_text((40, 200), "x = 8 cos(10t + pi/3)", fontsize=22)
                page.insert_text(
                    (40, 240), "Keep original equation and symbols.", fontsize=18
                )
                pixmap = page.get_pixmap(dpi=200)
                scan_page = scan.new_page(width=600, height=800)
                scan_page.insert_image(scan_page.rect, pixmap=pixmap)
                scan.save(source)
                content_before = scan_page.get_pixmap(
                    dpi=200, clip=pymupdf.Rect(0, 150, 600, 280)
                ).samples
            result = tool.process_pdf(source, tool.Config(ocr_dpi=200))
            self.assertEqual(result.status, "success", sys.stdout.getvalue())
            self.assertEqual(result.ocr_pages, 1)
            self.assertEqual(result.watermarks_removed, 5)
            with pymupdf.open(source) as doc:
                self.assertIn("cos", doc[0].get_text())
                self.assertEqual(
                    doc[0]
                    .get_pixmap(dpi=200, clip=pymupdf.Rect(0, 150, 600, 280))
                    .samples,
                    content_before,
                )
            poppler = shutil.which("pdftoppm")
            if poppler:
                prefix = str(Path(directory) / "poppler")
                subprocess.run(
                    [
                        poppler,
                        "-f",
                        "1",
                        "-singlefile",
                        "-scale-to",
                        "1600",
                        "-png",
                        str(source),
                        prefix,
                    ],
                    check=True,
                    capture_output=True,
                )
                with Image.open(prefix + ".png") as rendered:
                    # Không còn viền watermark khi trình render khác đổi tỷ lệ.
                    for box in (
                        (0, 0, 1200, 120),
                        (0, 1500, 1200, 1600),
                        (520, 920, 1150, 1060),
                    ):
                        # Giữ nhiễu nền <=6 mức xám; viền alpha lỗi (~191) phải fail.
                        for low, _high in rendered.crop(box).getextrema():
                            self.assertGreaterEqual(low, 249)

    def test_strip_quickpdf_watermark_overlays_removes_box_links_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "qpdf_overlay.pdf"
            dest = Path(directory) / "qpdf_cleaned.pdf"
            with pikepdf.new() as pdf:
                page = pdf.add_blank_page(page_size=(600, 842))
                page["/Resources"] = pikepdf.Dictionary(
                    ExtGState=pikepdf.Dictionary(
                        {
                            "/QuickPDFGS1234": pikepdf.Dictionary(
                                Type=pikepdf.Name("/ExtGState"), CA=0.5, ca=0.5
                            )
                        }
                    ),
                    Font=pikepdf.Dictionary(
                        {"/QuickPDFF1234": pikepdf.Dictionary(Type=pikepdf.Name("/Font"))}
                    ),
                )
                page.Contents = pdf.make_stream(
                    b"q\n/QuickPDFGS1234 gs\n1 1 1 rg\n250 822 m 250 838 l 850 838 l 850 822 l h f\n"
                    b"q\n/QuickPDFF1234 12 Tf\nBT\n() Tj\nET\nQ\nQ\n"
                )
                page["/Annots"] = pikepdf.Array(
                    [
                        pikepdf.Dictionary(
                            Subtype=pikepdf.Name("/Link"),
                            Rect=pikepdf.Array([249, 821, 851, 839]),
                            A=pikepdf.Dictionary(
                                S=pikepdf.Name("/URI"),
                                URI=pikepdf.String("https://TaiLieuOnThi.Net"),
                            ),
                        )
                    ]
                )
                pdf.docinfo["/Author"] = "https://tailieuonthi.net"
                pdf.docinfo["/Subject"] = "Tài Liệu Ôn Thi Group"
                pdf.save(source)

            blocks, links, meta = tool.strip_quickpdf_watermark_overlays(
                source, dest, 90.0
            )
            self.assertGreaterEqual(blocks, 1)
            self.assertEqual((links, meta), (1, 2))
            with pikepdf.open(dest) as pdf:
                page = pdf.pages[0]
                self.assertEqual(page.Contents.read_bytes().strip(), b"")
                self.assertNotIn("/Annots", page)
                self.assertNotIn("/ExtGState", page["/Resources"])
                self.assertNotIn("/Font", page["/Resources"])
                self.assertNotIn("/Author", pdf.docinfo)
                self.assertNotIn("/Subject", pdf.docinfo)


if __name__ == "__main__":
    unittest.main()
