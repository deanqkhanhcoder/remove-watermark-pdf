"""Auto PDF Unlocker V2 + OCR Watermark Cleaner (Mapstudy / Thầy Vũ Ngọc Anh - VNA).

Cài đặt:
    pip install pikepdf pymupdf rapidfuzz
OCR scan (Tesseract tích hợp trong PyMuPDF):
    pip install pillow numpy opencv-python
    Cần eng.traineddata và vie.traineddata trong ./tessdata, TESSDATA_PREFIX hoặc --tessdata.
    OCR thêm lớp chữ ẩn; hình công thức vẫn giữ theo ảnh gốc.
    Vùng watermark không tách an toàn được xuất bản review, không đè bản gốc.

Chạy:
    python auto_pdf_unlockerV2.py
    python auto_pdf_unlockerV2.py --self-test
    python auto_pdf_unlockerV2.py --tessdata ./tessdata --ocr-regions all file.pdf
    python auto_pdf_unlockerV2.py --workers 6 file.pdf
    python auto_pdf_unlockerV2.py --no-cache file.pdf

Tốc độ:
    Mặc định OCR song song tối đa 6 trang; không giảm DPI hay bỏ kiểm tra bảo toàn chữ.
    Cache chỉ dùng khi PDF nguồn, kết quả, cấu hình, script và dữ liệu OCR chưa đổi.
    Tốc độ cache không phải tốc độ OCR mới; không bảo đảm 5 trang/giây cho scan mới.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

# Mỗi process xử lý một trang; không để OCR/OpenMP tạo thêm nhiều luồng lồng nhau.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def _ensure_dependencies() -> None:
    """Tự động kiểm tra và cài đặt các thư viện phụ thuộc nếu thiếu, sau đó khởi động lại."""
    required = {
        "pikepdf": "pikepdf",
        "pymupdf": "pymupdf",
        "rapidfuzz": "rapidfuzz",
        "PIL": "pillow",
        "cv2": "opencv-python",
        "numpy": "numpy",
        "rapidocr_onnxruntime": "rapidocr_onnxruntime",
        "onnxruntime": "onnxruntime-directml",
    }
    missing = []
    for mod_name, pkg_name in required.items():
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pkg_name)

    if missing:
        import subprocess
        print(f"[*] Phát hiện thiếu thư viện: {', '.join(missing)}. Đang tự động cài đặt...")
        cmd = [sys.executable, "-m", "pip", "install", *missing]
        res = subprocess.run(cmd)
        if res.returncode == 0:
            print("[+] Cài đặt hoàn tất. Đang tự khởi động lại chương trình...")
            os.execv(sys.executable, [sys.executable] + sys.argv)
        else:
            sys.exit(f"[!] Cài đặt thất bại ({res.returncode}). Vui lòng chạy lệnh: {' '.join(cmd)}")


_ensure_dependencies()

try:
    import pikepdf
except ImportError as exc:
    raise SystemExit(
        "Thiếu pikepdf. Chạy: pip install pikepdf pymupdf rapidfuzz"
    ) from exc

try:
    import pymupdf
except ImportError:
    try:
        import fitz as pymupdf
    except ImportError as exc:
        raise SystemExit(
            "Thiếu PyMuPDF. Chạy: pip install pikepdf pymupdf rapidfuzz"
        ) from exc

try:
    from rapidfuzz.fuzz import ratio as _rapidfuzz_ratio
except ImportError:
    _rapidfuzz_ratio = None

_rapid_ocr_instance: Any = None


CREATE_BACKUP = True
KEEP_BACKUP = True
DRY_RUN = False
FUZZY_THRESHOLD = 90.0
ENABLE_OCR_FALLBACK = True
REMOVE_TEXT_WATERMARKS = True
REMOVE_IMAGE_WATERMARKS = True
OCR_DPI = 300
OCR_CONFIDENCE = 80.0
MAX_WINDOW_DELTA = 4
REPLACE_RETRIES = 3

WATERMARK_PATTERNS = ("hoconlinetaimapstudy", "thayvungocanhvna")
WATERMARK_ANCHORS = {
    "hoconlinetaimapstudy": ("hoc", "mapstudy"),
    "thayvungocanhvna": ("ngoc", "vna"),
}
TEMP_MARKER = ".__tmp__.pdf"


@dataclass(frozen=True)
class Config:
    create_backup: bool = CREATE_BACKUP
    keep_backup: bool = KEEP_BACKUP
    dry_run: bool = DRY_RUN
    fuzzy_threshold: float = FUZZY_THRESHOLD
    enable_ocr_fallback: bool = ENABLE_OCR_FALLBACK
    remove_text_watermarks: bool = REMOVE_TEXT_WATERMARKS
    remove_image_watermarks: bool = REMOVE_IMAGE_WATERMARKS
    ocr_dpi: int = OCR_DPI
    # Ngưỡng match chuỗi OCR; PyMuPDF không trả confidence nhận dạng từng từ.
    ocr_confidence: float = OCR_CONFIDENCE
    ocr_language: str = "vie+eng"
    tessdata: str | None = None
    ocr_regions: str = "all"
    margin_fraction: float = 0.15
    expected_watermarks: tuple[int, int, int] | None = None
    workers: int = min(6, os.cpu_count() or 1)
    use_cache: bool = True
    ocr_device: str = "auto"

    def __post_init__(self) -> None:
        if not 1 <= self.workers <= 32:
            raise ValueError("Số worker phải trong khoảng 1..32")
        if not 72 <= self.ocr_dpi <= 600:
            raise ValueError("OCR DPI phải trong khoảng 72..600")
        if not 0 < self.margin_fraction < 0.5:
            raise ValueError("Tỷ lệ header/footer phải lớn hơn 0 và nhỏ hơn 0.5")
        if self.ocr_regions not in {"all", "header-footer"}:
            raise ValueError("ocr_regions phải là all hoặc header-footer")
        if not 0 <= self.ocr_confidence <= 100 or not 0 <= self.fuzzy_threshold <= 100:
            raise ValueError("Ngưỡng nhận diện phải trong khoảng 0..100")
        if self.expected_watermarks is not None and (
            len(self.expected_watermarks) != 3
            or any(value < 0 for value in self.expected_watermarks)
        ):
            raise ValueError(
                "Số watermark kỳ vọng cần 3 số không âm: header footer body"
            )


@dataclass(frozen=True)
class Character:
    text: str
    bbox: tuple[float, float, float, float]
    span: dict[str, Any]
    direction: tuple[float, float]


@dataclass(frozen=True)
class Match:
    page_number: int
    text: str
    pattern: str
    score: float
    characters: tuple[Character, ...]
    source: str = "text"


@dataclass
class FileResult:
    status: str
    watermarks_removed: int = 0
    restrictions_fixed: int = 0
    ocr_pages: int = 0
    watermarks_remaining: int = 0
    cached_pages: int = 0


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode, chữ thường và khoảng trắng nhưng giữ khả năng đọc."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    normalized: list[str] = []
    source_indexes: list[int] = []
    for source_index, char in enumerate(text):
        decomposed = unicodedata.normalize("NFKD", char.casefold())
        for item in decomposed:
            if unicodedata.combining(item):
                continue
            if item.isalnum():
                normalized.append(item)
                source_indexes.append(source_index)
    return "".join(normalized), source_indexes


def normalize_for_matching(text: str) -> str:
    """Bỏ dấu, khoảng trắng và punctuation để chịu lỗi extraction/OCR."""
    return _normalize_with_map(text)[0]


def similarity(left: str, right: str) -> float:
    """Trả similarity 0..100; dùng rapidfuzz nếu có, stdlib nếu không."""
    if _rapidfuzz_ratio is not None:
        return float(_rapidfuzz_ratio(left, right))
    return SequenceMatcher(None, left, right, autojunk=False).ratio() * 100.0


def _required_anchors(pattern: str) -> tuple[str, ...]:
    return WATERMARK_ANCHORS.get(pattern, (pattern,))


def _best_pattern_window(
    normalized: str, pattern: str
) -> tuple[int, int, float] | None:
    if pattern in normalized:
        start = normalized.index(pattern)
        return start, start + len(pattern), 100.0

    minimum = max(8, len(pattern) - MAX_WINDOW_DELTA)
    maximum = min(len(normalized), len(pattern) + MAX_WINDOW_DELTA)
    best: tuple[int, int, float] | None = None
    for size in range(minimum, maximum + 1):
        for start in range(0, len(normalized) - size + 1):
            candidate = normalized[start : start + size]
            if not all(anchor in candidate for anchor in _required_anchors(pattern)):
                continue
            score = similarity(candidate, pattern)
            if best is None or score > best[2]:
                best = (start, start + size, score)
    return best


def watermark_match(
    text: str, threshold: float = FUZZY_THRESHOLD
) -> tuple[str, float, int, int] | None:
    """Tìm cửa sổ watermark tốt nhất và vị trí trong chuỗi đã normalize."""
    normalized = normalize_for_matching(text)
    best: tuple[str, float, int, int] | None = None
    for pattern in WATERMARK_PATTERNS:
        result = _best_pattern_window(normalized, pattern)
        if result is None or result[2] < threshold:
            continue
        candidate = (pattern, result[2], result[0], result[1])
        if best is None or candidate[1] > best[1]:
            best = candidate
    return best


def is_watermark_text(text: str, threshold: float = FUZZY_THRESHOLD) -> bool:
    return watermark_match(text, threshold) is not None


def discover_pdfs(folder: Path) -> list[Path]:
    """Liệt kê PDF nguồn, loại file tạm và backup."""
    files: list[Path] = []
    for path in folder.glob("*.pdf"):
        lower = path.name.casefold()
        if lower.endswith((".tmp.pdf", ".bak.pdf", TEMP_MARKER)) or any(
            marker in lower for marker in (".__tmp__", ".__unlock__", ".__review__")
        ):
            continue
        files.append(path)
    return sorted(files, key=lambda item: item.name.casefold())


def _line_characters(line: dict[str, Any]) -> list[Character]:
    direction = tuple(line.get("dir", (1.0, 0.0)))
    characters: list[Character] = []
    for span in line.get("spans", []):
        for char in span.get("chars", []):
            text = char.get("c", "")
            if text:
                characters.append(Character(text, tuple(char["bbox"]), span, direction))
    return characters


def _expand_url_prefix(text: str, source_start: int, pattern: str) -> int:
    return source_start


def _match_line(
    page_number: int, characters: list[Character], threshold: float
) -> list[Match]:
    text = "".join(char.text for char in characters)
    remaining = text
    offset = 0
    matches: list[Match] = []
    while remaining:
        normalized, index_map = _normalize_with_map(remaining)
        found = watermark_match(remaining, threshold)
        if found is None or not index_map:
            break
        pattern, score, normalized_start, normalized_end = found
        source_start = index_map[normalized_start]
        source_end = index_map[normalized_end - 1] + 1
        source_start = _expand_url_prefix(remaining, source_start, pattern)
        absolute_start = offset + source_start
        absolute_end = offset + source_end
        selected = tuple(characters[absolute_start:absolute_end])
        if not selected:
            break
        matches.append(
            Match(
                page_number, text[absolute_start:absolute_end], pattern, score, selected
            )
        )
        offset = absolute_end
        remaining = text[offset:]
    return matches


def find_watermark_spans(
    document: Any, threshold: float, *, report_pages: bool = True
) -> list[Match]:
    """Gom chars từ mọi span cùng line rồi fuzzy-match, giữ bbox từng glyph."""
    matches: list[Match] = []
    for page_index, page in enumerate(document):
        if report_pages:
            print(f"  [TEXT] Scanning page {page_index + 1}/{document.page_count}")
        raw = page.get_text(
            "rawdict",
            sort=False,
            flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
        )
        for block in raw.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                matches.extend(
                    _match_line(page_index + 1, _line_characters(line), threshold)
                )
    return matches


def _shown_text(instruction: Any) -> str:
    """Lấy raw text từ một PDF text-show operator."""
    operator = str(instruction.operator)
    operands = list(instruction.operands)
    if operator == "TJ":
        return "".join(
            str(item)
            for item in operands[0]
            if isinstance(item, pikepdf.Object)
            and item._type_code == pikepdf.ObjectType.string
        )
    if operator in {"Tj", "'", '"'} and operands:
        return str(operands[-1])
    return ""


def _blank_text_show(instruction: Any) -> Any:
    """Giữ nguyên vị trí/layout, chỉ thay chuỗi được vẽ bằng chuỗi rỗng."""
    operator = str(instruction.operator)
    operands = list(instruction.operands)
    if operator == "TJ":
        operands[0] = pikepdf.Array(
            [
                pikepdf.String(b"")
                if isinstance(item, pikepdf.Object)
                and item._type_code == pikepdf.ObjectType.string
                else item
                for item in operands[0]
            ]
        )
    elif operator in {"Tj", "'", '"'} and operands:
        operands[-1] = pikepdf.String(b"")
    return pikepdf.ContentStreamInstruction(operands, instruction.operator)


def _watermark_only_count(text: str, threshold: float) -> int:
    """Chỉ chấp nhận text object không chứa chữ nào ngoài watermark."""
    remaining = text
    count = 0
    while remaining:
        normalized, index_map = _normalize_with_map(remaining)
        found = watermark_match(remaining, threshold)
        if found is None or not index_map:
            break
        pattern, _score, normalized_start, normalized_end = found
        source_start = index_map[normalized_start]
        source_end = index_map[normalized_end - 1] + 1
        source_start = _expand_url_prefix(remaining, source_start, pattern)
        remaining = remaining[:source_start] + remaining[source_end:]
        count += 1
    return count if not remaining.strip() else 0


def _blank_watermark_text_objects(instructions: list[Any], threshold: float) -> int:
    """Blank BT..ET chỉ khi toàn bộ chữ bên trong là watermark."""
    start: int | None = None
    show_indexes: list[int] = []
    shown: list[str] = []
    removed = 0
    for index, instruction in enumerate(instructions):
        if not isinstance(instruction, pikepdf.ContentStreamInstruction):
            continue
        operator = str(instruction.operator)
        if operator == "BT":
            start = index
            show_indexes = []
            shown = []
        elif start is not None and operator in {"Tj", "TJ", "'", '"'}:
            show_indexes.append(index)
            shown.append(_shown_text(instruction))
        elif start is not None and operator == "ET":
            count = _watermark_only_count("".join(shown), threshold)
            if count:
                for show_index in show_indexes:
                    instructions[show_index] = _blank_text_show(
                        instructions[show_index]
                    )
                removed += count
            start = None
    return removed


def _strip_quickpdf_watermark_blocks(
    instructions: list[Any], threshold: float
) -> tuple[list[Any], int]:
    """Xóa trọn khối q..Q do QuickPDF chèn (gồm nền trắng mờ + text watermark/rỗng)."""
    stack: list[int] = []
    keep = [True] * len(instructions)
    removed = 0
    for index, instruction in enumerate(instructions):
        if not isinstance(instruction, pikepdf.ContentStreamInstruction):
            continue
        operator = str(instruction.operator)
        if operator == "q":
            stack.append(index)
        elif operator == "Q" and stack:
            start = stack.pop()
            has_quickpdf = False
            has_do = False
            shown: list[str] = []
            for j in range(start, index + 1):
                item = instructions[j]
                if not isinstance(item, pikepdf.ContentStreamInstruction):
                    continue
                op = str(item.operator)
                if op == "Do":
                    has_do = True
                    break
                if op in {"gs", "Tf"} and item.operands:
                    name = str(item.operands[0])
                    if name.startswith("/QuickPDFGS") or name.startswith("/QuickPDFF"):
                        has_quickpdf = True
                elif op in {"Tj", "TJ", "'", '"'}:
                    shown.append(_shown_text(item))
            if not has_quickpdf or has_do:
                continue
            combined = "".join(shown)
            if not combined.strip() or _watermark_only_count(combined, threshold) > 0:
                if any(keep[start : index + 1]):
                    for j in range(start, index + 1):
                        keep[j] = False
                    removed += 1
    if not removed:
        return instructions, 0
    return [ins for ins, flag in zip(instructions, keep) if flag], removed


def _cleanup_quickpdf_resources(page: Any) -> None:
    """Dọn ExtGState/Font của QuickPDF khi không còn dùng trong content stream."""
    resources = page.get("/Resources")
    if not isinstance(resources, pikepdf.Dictionary):
        return
    raw_stream = b""
    contents = page.get("/Contents")
    if isinstance(contents, pikepdf.Stream):
        raw_stream = contents.read_bytes()
    elif isinstance(contents, pikepdf.Array):
        raw_stream = b"".join(
            s.read_bytes() for s in contents if isinstance(s, pikepdf.Stream)
        )
    for res_key, prefix in (("/ExtGState", "/QuickPDFGS"), ("/Font", "/QuickPDFF")):
        table = resources.get(res_key)
        if not isinstance(table, pikepdf.Dictionary):
            continue
        for key in [str(k) for k in table.keys() if str(k).startswith(prefix)]:
            if key.encode("latin1") not in raw_stream:
                del table[key]
        if not len(table):
            del resources[res_key]


def strip_quickpdf_watermark_overlays(
    source: Path, destination: Path, threshold: float
) -> tuple[int, int, int]:
    """Xóa các khối overlay QuickPDF (ô trắng mờ), link watermark và metadata."""
    with pikepdf.open(source) as pdf:
        blocks_removed = 0
        links_removed = 0
        for page in pdf.pages:
            instructions = list(pikepdf.parse_content_stream(page))
            cleaned_instrs, count = _strip_quickpdf_watermark_blocks(
                instructions, threshold
            )
            if count:
                page.Contents = pdf.make_stream(
                    pikepdf.unparse_content_stream(cleaned_instrs)
                )
                _cleanup_quickpdf_resources(page)
                blocks_removed += count
            links_removed += _remove_watermark_annotations(page, threshold)
        meta_removed = _remove_watermark_metadata(pdf, threshold)
        if blocks_removed or links_removed or meta_removed:
            pdf.save(destination, compress_streams=True)
    return blocks_removed, links_removed, meta_removed


def _parse_tounicode_cmap(data: bytes) -> dict[bytes, str]:
    """Đọc /ToUnicode CMap (bfchar + bfrange dạng đơn và mảng)."""
    text = data.decode("latin1", errors="replace")
    cmap: dict[bytes, str] = {}
    for block in re.finditer(r"beginbfchar\s*(.*?)\s*endbfchar", text, re.S):
        for src, dst in re.findall(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block.group(1)
        ):
            cmap[bytes.fromhex(src)] = bytes.fromhex(dst).decode(
                "utf-16-be", errors="replace"
            )
    for block in re.finditer(r"beginbfrange\s*(.*?)\s*endbfrange", text, re.S):
        for match in re.finditer(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:\[(.*?)\]|<([0-9A-Fa-f]+)>)",
            block.group(1),
            re.S,
        ):
            start_hex, end_hex, array_body, dst_hex = match.groups()
            width = len(start_hex) // 2
            start = int(start_hex, 16)
            end = int(end_hex, 16)
            if array_body is not None:
                items = re.findall(r"<([0-9A-Fa-f]+)>", array_body)
                for offset, item in enumerate(items):
                    if start + offset > end:
                        break
                    cmap[(start + offset).to_bytes(width, "big")] = bytes.fromhex(
                        item
                    ).decode("utf-16-be", errors="replace")
            elif dst_hex is not None:
                dst_start = int(dst_hex, 16)
                for code in range(start, end + 1):
                    cmap[code.to_bytes(width, "big")] = chr(dst_start + (code - start))
    return cmap


def _page_tounicode_cmaps(page: Any) -> dict[str, dict[bytes, str]]:
    resources = page.get("/Resources")
    if not isinstance(resources, pikepdf.Dictionary):
        return {}
    fonts = resources.get("/Font")
    if not isinstance(fonts, pikepdf.Dictionary):
        return {}
    cmaps: dict[str, dict[bytes, str]] = {}
    for key, font in fonts.items():
        if isinstance(font, pikepdf.Dictionary) and "/ToUnicode" in font:
            stream = font["/ToUnicode"]
            if isinstance(stream, pikepdf.Stream):
                cmaps[str(key)] = _parse_tounicode_cmap(stream.read_bytes())
    return cmaps


def _decode_shown_text(instruction: Any, cmap: dict[bytes, str] | None) -> str:
    operator = str(instruction.operator)
    operands = list(instruction.operands)
    if operator == "TJ" and operands:
        raw_parts = [
            bytes(item)
            for item in operands[0]
            if isinstance(item, pikepdf.Object)
            and item._type_code == pikepdf.ObjectType.string
        ]
    elif operator in {"Tj", "'", '"'} and operands:
        raw_parts = [bytes(operands[-1])]
    else:
        return ""
    if not cmap:
        return "".join(part.decode("latin1", errors="replace") for part in raw_parts)
    key_len = max((len(k) for k in cmap), default=2)
    out: list[str] = []
    for part in raw_parts:
        for i in range(0, len(part), key_len):
            out.append(cmap.get(part[i : i + key_len], ""))
    return "".join(out)


def _blank_watermark_run_segments(
    instructions: list[Any], page: Any, threshold: float, gap_limit: float = 40.0
) -> int:
    """Blank nhiều BT..ET rời nhau (Word/CID font) khi cả segment cùng baseline chỉ là watermark."""
    cmaps = _page_tounicode_cmaps(page)
    runs: list[dict[str, Any]] = []
    font: str | None = None
    in_bt = False
    tm: tuple[float, float] | None = None
    show_indexes: list[int] = []
    chunks: list[str] = []
    font_size = 12.0

    for index, instruction in enumerate(instructions):
        if not isinstance(instruction, pikepdf.ContentStreamInstruction):
            continue
        operator = str(instruction.operator)
        operands = list(instruction.operands)
        if operator == "BT":
            in_bt = True
            tm = None
            show_indexes = []
            chunks = []
        elif in_bt:
            if operator == "Tf" and operands:
                font = str(operands[0])
                if len(operands) > 1:
                    try:
                        font_size = abs(float(operands[1]))
                    except (TypeError, ValueError):
                        pass
            elif operator == "Tm" and len(operands) == 6:
                try:
                    tm = (float(operands[4]), float(operands[5]))
                except (TypeError, ValueError):
                    pass
            elif operator in {"Tj", "TJ", "'", '"'}:
                show_indexes.append(index)
                chunks.append(_decode_shown_text(instruction, cmaps.get(font or "")))
            elif operator == "ET":
                in_bt = False
                if tm is not None and show_indexes:
                    runs.append(
                        {
                            "x": tm[0],
                            "y": tm[1],
                            "text": "".join(chunks),
                            "show_indexes": show_indexes,
                            "font_size": font_size,
                        }
                    )

    if not runs:
        return 0

    # Gom theo baseline y (sai số <= 1pt)
    runs.sort(key=lambda r: (r["y"], r["x"]))
    baselines: list[list[dict[str, Any]]] = []
    for run in runs:
        if baselines and abs(run["y"] - baselines[-1][0]["y"]) <= 1.0:
            baselines[-1].append(run)
        else:
            baselines.append([run])

    removed = 0
    for line in baselines:
        line.sort(key=lambda r: r["x"])
        segments: list[list[dict[str, Any]]] = []
        prev_right: float | None = None
        for run in line:
            text = run["text"]
            if not text.strip():
                if segments:
                    segments[-1].append(run)
                continue
            approx_width = max(len(text), 1) * run["font_size"] * 0.55
            if (
                not segments
                or prev_right is None
                or (run["x"] - prev_right) > gap_limit
            ):
                segments.append([run])
            else:
                segments[-1].append(run)
            prev_right = max(prev_right or run["x"], run["x"] + approx_width)

        for segment in segments:
            combined = "".join(r["text"] for r in segment)
            if not combined.strip():
                continue
            count = _watermark_only_count(combined, threshold)
            if count:
                first_non_ws = next(
                    i for i, r in enumerate(segment) if r["text"].strip()
                )
                last_non_ws = max(
                    i for i, r in enumerate(segment) if r["text"].strip()
                )
                for run in segment[first_non_ws : last_non_ws + 1]:
                    for show_index in run["show_indexes"]:
                        instructions[show_index] = _blank_text_show(
                            instructions[show_index]
                        )
                removed += count
    return removed


def remove_text_watermark_commands(
    source: Path, destination: Path, threshold: float
) -> int:
    """Xóa đúng text-show command và khối overlay QuickPDF; không mất chữ bên dưới."""
    with pikepdf.open(source) as pdf:
        removed = 0
        for page in pdf.pages:
            instructions = list(pikepdf.parse_content_stream(page))
            instructions, qpdf_removed = _strip_quickpdf_watermark_blocks(
                instructions, threshold
            )
            removed += qpdf_removed
            removed += _blank_watermark_text_objects(instructions, threshold)
            removed += _blank_watermark_run_segments(instructions, page, threshold)
            page.Contents = pdf.make_stream(
                pikepdf.unparse_content_stream(instructions)
            )
            if qpdf_removed:
                _cleanup_quickpdf_resources(page)
            _remove_watermark_annotations(page, threshold)

        for obj in pdf.objects:
            if not isinstance(obj, pikepdf.Stream):
                continue
            if obj.get("/Subtype") != pikepdf.Name("/Form"):
                continue
            instructions = list(pikepdf.parse_content_stream(obj))
            count = _blank_watermark_text_objects(instructions, threshold)
            if count:
                obj.write(pikepdf.unparse_content_stream(instructions))
                removed += count

        if not removed:
            raise ValueError(
                "Tìm thấy watermark nhưng không ánh xạ được text-show command an toàn"
            )
        _remove_watermark_metadata(pdf, threshold)
        pdf.save(destination, compress_streams=True)
    return removed


def _find_quickpdf_original_xobject(page: Any) -> tuple[str, str] | None:
    """Tìm ảnh gốc sạch bị QuickPDF bỏ quên trong /Resources/XObject khi rasterize."""
    instructions = list(pikepdf.parse_content_stream(page))
    do_names: list[str] = []
    for instruction in instructions:
        if not isinstance(instruction, pikepdf.ContentStreamInstruction):
            continue
        operator = str(instruction.operator)
        if operator in {"Tj", "TJ", "'", '"'}:
            return None
        if operator == "Do" and instruction.operands:
            do_names.append(str(instruction.operands[0]))
    if len(do_names) != 1 or not do_names[0].startswith("/QuickPDFIm"):
        return None
    drawn_name = do_names[0]
    resources = page.get("/Resources")
    if not isinstance(resources, pikepdf.Dictionary):
        return None
    xobjects = resources.get("/XObject")
    if not isinstance(xobjects, pikepdf.Dictionary) or drawn_name not in xobjects:
        return None
    drawn_obj = xobjects[drawn_name]
    if not isinstance(drawn_obj, pikepdf.Stream):
        return None
    drawn_w = int(drawn_obj.get("/Width", 0))
    drawn_h = int(drawn_obj.get("/Height", 0))
    if drawn_w <= 0 or drawn_h <= 0:
        return None
    target_ratio = drawn_w / drawn_h

    candidates: list[str] = []
    for key, obj in xobjects.items():
        name = str(key)
        if name == drawn_name or name.startswith("/QuickPDFIm"):
            continue
        if not isinstance(obj, pikepdf.Stream):
            continue
        if obj.get("/Subtype") != pikepdf.Name("/Image"):
            continue
        width = int(obj.get("/Width", 0))
        height = int(obj.get("/Height", 0))
        if width < 500 or height < 500:
            continue
        if abs((width / height) - target_ratio) / target_ratio <= 0.05:
            candidates.append(name)
    return (drawn_name, candidates[0]) if len(candidates) == 1 else None


def find_recoverable_quickpdf_pages(source: Path) -> list[int]:
    """Trả về danh sách chỉ số trang (0-based) có ảnh gốc sạch ẩn dưới lớp QuickPDFIm."""
    indexes: list[int] = []
    with pikepdf.open(source) as pdf:
        for index, page in enumerate(pdf.pages):
            if _find_quickpdf_original_xobject(page) is not None:
                indexes.append(index)
    return indexes


def _remove_watermark_annotations(page: Any, threshold: float) -> int:
    """Xóa các /Link annotation trỏ tới URL watermark."""
    if "/Annots" not in page:
        return 0
    annots = page["/Annots"]
    if not isinstance(annots, pikepdf.Array):
        return 0
    kept = []
    removed = 0
    for annot in annots:
        if (
            isinstance(annot, pikepdf.Dictionary)
            and annot.get("/Subtype") == pikepdf.Name("/Link")
            and isinstance(annot.get("/A"), pikepdf.Dictionary)
            and "/URI" in annot["/A"]
            and is_watermark_text(str(annot["/A"]["/URI"]), threshold)
        ):
            removed += 1
            continue
        kept.append(annot)
    if removed:
        if kept:
            page["/Annots"] = pikepdf.Array(kept)
        else:
            del page["/Annots"]
    return removed


def _remove_watermark_metadata(pdf: Any, threshold: float) -> int:
    """Xóa metadata (Author/Subject/Keywords/Title) chứa watermark."""
    removed = 0
    for key in ("/Author", "/Subject", "/Keywords", "/Title"):
        if key in pdf.docinfo and is_watermark_text(str(pdf.docinfo[key]), threshold):
            del pdf.docinfo[key]
            removed += 1
    return removed


def recover_quickpdf_original_images(
    source: Path, destination: Path, threshold: float
) -> tuple[int, int]:
    """Khôi phục ảnh gốc chưa đóng dấu từ /Resources/XObject, xóa ảnh QuickPDFIm và link watermark."""
    with pikepdf.open(source) as pdf:
        recovered_pages = 0
        removed_links = 0
        for page in pdf.pages:
            found = _find_quickpdf_original_xobject(page)
            if found is None:
                continue
            drawn_name, original_name = found
            instructions = list(pikepdf.parse_content_stream(page))
            for idx, instruction in enumerate(instructions):
                if (
                    isinstance(instruction, pikepdf.ContentStreamInstruction)
                    and str(instruction.operator) == "Do"
                    and instruction.operands
                    and str(instruction.operands[0]) == drawn_name
                ):
                    instructions[idx] = pikepdf.ContentStreamInstruction(
                        [pikepdf.Name(original_name)], instruction.operator
                    )
            page.Contents = pdf.make_stream(
                pikepdf.unparse_content_stream(instructions)
            )
            resources = page["/Resources"]
            del resources["/XObject"][drawn_name]
            fonts = resources.get("/Font")
            if isinstance(fonts, pikepdf.Dictionary):
                for font_name in [
                    str(k) for k in fonts.keys() if str(k).startswith("/QuickPDFF")
                ]:
                    del fonts[font_name]
                if not len(fonts):
                    del resources["/Font"]
            removed_links += _remove_watermark_annotations(page, threshold)
            recovered_pages += 1
        if recovered_pages:
            _remove_watermark_metadata(pdf, threshold)
            pdf.save(destination, compress_streams=True)
    return recovered_pages, removed_links


def _character_key(char: Character) -> tuple[str, float, float, float, float]:
    return (char.text, *(round(value, 3) for value in char.bbox))


def _character_inventory(document: Any) -> list[Counter[Any]]:
    inventories: list[Counter[Any]] = []
    for page in document:
        inventory: Counter[Any] = Counter()
        raw = page.get_text(
            "rawdict",
            sort=False,
            flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
        )
        for block in raw.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                inventory.update(
                    _character_key(char) for char in _line_characters(line)
                )
        inventories.append(inventory)
    return inventories


def _expected_inventory(document: Any, matches: list[Match]) -> list[Counter[Any]]:
    inventories = _character_inventory(document)
    for match in matches:
        inventory = inventories[match.page_number - 1]
        for char in match.characters:
            key = _character_key(char)
            if inventory[key] <= 0:
                raise ValueError("Không lập được baseline bảo toàn chữ")
            inventory[key] -= 1
            if inventory[key] == 0:
                del inventory[key]
    return inventories


def scan_page_indexes(document: Any) -> list[int]:
    """Nhận diện cả scan chia thành nhiều image tile, không chỉ đếm image."""
    indexes = []
    for index, page in enumerate(document):
        text = "".join(
            line
            for line in page.get_text().splitlines()
            if line.strip()
        )
        if text:
            continue
        # Fast-path: trang scan cỡ lớn (VD JPXDecode) tránh giải mã toàn bộ qua get_image_info().
        page_ratio = page.rect.width / max(page.rect.height, 1.0)
        fast_matched = False
        for img in page.get_images(full=True):
            width, height = img[2], img[3]
            if width >= 1000 and height >= 1000:
                img_ratio = width / max(height, 1.0)
                if abs(img_ratio - page_ratio) / max(page_ratio, 1e-6) <= 0.12:
                    fast_matched = True
                    break
        if fast_matched:
            indexes.append(index)
            continue
        rects = [
            pymupdf.Rect(info["bbox"]) & page.rect for info in page.get_image_info()
        ]
        edges = sorted({x for rect in rects for x in (rect.x0, rect.x1)})
        area = 0.0
        for left, right in zip(edges, edges[1:]):
            intervals = sorted(
                (rect.y0, rect.y1)
                for rect in rects
                if rect.x0 <= left and rect.x1 >= right and not rect.is_empty
            )
            end = page.rect.y0
            for top, bottom in intervals:
                area += (right - left) * max(0, bottom - max(top, end))
                end = max(end, bottom)
        if area >= page.rect.get_area() * 0.9:
            indexes.append(index)
    return indexes


def _check_ocr_runtime(config: Config) -> None:
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "OCR scan cần: pip install pillow numpy opencv-python"
        ) from exc
    try:
        folder = Path(_tessdata_path(config))
    except RuntimeError as exc:
        raise RuntimeError(
            "Thiếu tessdata: cài dữ liệu Tesseract vie+eng rồi dùng --tessdata PATH"
        ) from exc
    missing = [
        lang
        for lang in config.ocr_language.split("+")
        if not (folder / f"{lang}.traineddata").is_file()
    ]
    if missing:
        raise RuntimeError(f"Thiếu traineddata tại {folder}: {', '.join(missing)}")


def _get_rapid_ocr(config: Config) -> Any:
    global _rapid_ocr_instance
    if _rapid_ocr_instance is not None:
        return _rapid_ocr_instance
    _gpu_device_id: int | None = None
    try:
        from rapidocr_onnxruntime.utils.infer_engine import OrtInferSession
        import onnxruntime as ort

        providers = ort.get_available_providers()
        # DirectML execution provider on Windows provides direct GPU acceleration for CMP 30HX and discrete GPUs
        if "DmlExecutionProvider" in providers:
            _gpu_device_id = 0
            def _custom_get_ep_list(self: Any) -> list[tuple[str, dict[str, Any]]]:
                self.use_cuda = False
                self.use_directml = True
                return [("DmlExecutionProvider", {"device_id": _gpu_device_id}), ("CPUExecutionProvider", {})]
            OrtInferSession._get_ep_list = _custom_get_ep_list
        from rapidocr_onnxruntime import RapidOCR
        _rapid_ocr_instance = RapidOCR()
        return _rapid_ocr_instance
    except Exception:
        return None


def _detect_words(image: Any, config: Config) -> list[tuple[Any, ...]]:
    """Nhận diện chữ ưu tiên GPU (CMP 30HX / discrete GPU) qua RapidOCR (DirectML/CUDA)."""
    if config.ocr_device != "cpu":
        rapid_ocr = _get_rapid_ocr(config)
        if rapid_ocr is not None:
            try:
                import numpy as np
                rgb = image.convert("RGB")
                img_np = np.array(rgb)
                results, _ = rapid_ocr(img_np)
                if not results:
                    return []
                words: list[tuple[Any, ...]] = []
                for item in results:
                    pts, text = item[0], item[1]
                    pts_np = np.array(pts)
                    x0, y0 = float(pts_np[:, 0].min()), float(pts_np[:, 1].min())
                    x1, y1 = float(pts_np[:, 0].max()), float(pts_np[:, 1].max())
                    words.append((x0, y0, x1, y1, text, 0, 0, 0))
                return words
            except Exception:
                pass
    _, words = _ocr_image(image, config)
    return words


def _tessdata_path(config: Config) -> str:
    if config.tessdata:
        return config.tessdata
    configured = os.environ.get("TESSDATA_PREFIX")
    if configured:
        return configured
    local = Path(__file__).resolve().parent / "tessdata"
    return str(local) if local.is_dir() else pymupdf.get_tessdata()


def _ocr_image(image: Any, config: Config) -> tuple[bytes, list[tuple[Any, ...]]]:
    """OCR không thay hình dạng chữ gốc; trả PDF có lớp text ẩn và word bbox."""
    rgb = image.convert("RGB")
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, rgb.width, rgb.height, rgb.tobytes(), False)
    pixmap.set_dpi(config.ocr_dpi, config.ocr_dpi)
    data = pixmap.pdfocr_tobytes(
        language=config.ocr_language, tessdata=_tessdata_path(config), compress=False
    )
    with pymupdf.open("pdf", data) as ocr:
        page = ocr[0]
        sx, sy = rgb.width / page.rect.width, rgb.height / page.rect.height
        words = [
            (w[0] * sx, w[1] * sy, w[2] * sx, w[3] * sy, *w[4:])
            for w in page.get_text("words")
        ]
    return data, words


def _ocr_name(text: str) -> str:
    # Chỉ dùng các biến thể nhầm ký tự này cho OCR, không nới matching text gốc.
    text = text.replace("|", "i").replace("ı", "i")
    normalized = normalize_for_matching(text).translate(str.maketrans("01lq", "oiig"))
    return re.sub(r"^(?:https?|www)", "", normalized)


def _ocr_line_matches(
    words: list[tuple[Any, ...]], threshold: float
) -> list[dict[str, Any]]:
    targets = [(pattern, _ocr_name(pattern)) for pattern in WATERMARK_PATTERNS]
    maximum = (
        max(len(target) for _, target in targets)
        * (200 - threshold)
        / max(threshold, 1)
    )
    lines: dict[tuple[int, int], list[tuple[Any, ...]]] = {}
    for word in words:
        lines.setdefault((word[5], word[6]), []).append(word)
    sorted_words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    vlines: list[list[tuple[Any, ...]]] = []
    for w in sorted_words:
        w_mid = (w[1] + w[3]) / 2
        w_h = max(1.0, w[3] - w[1])
        placed = False
        for line in vlines:
            line_mids = [(lw[1] + lw[3]) / 2 for lw in line]
            avg_mid = sum(line_mids) / len(line_mids)
            avg_h = sum(max(1.0, lw[3] - lw[1]) for lw in line) / len(line)
            if abs(w_mid - avg_mid) < 0.5 * min(w_h, avg_h):
                line.append(w)
                placed = True
                break
        if not placed:
            vlines.append([w])
    for i, vl in enumerate(vlines):
        vl.sort(key=lambda w: w[0])
        lines[(-1, i)] = vl
    matches = []
    for line in lines.values():
        used: set[int] = set()
        for start in range(len(line)):
            if start in used:
                continue
            best = None
            for end in range(start + 1, min(len(line), start + 24) + 1):
                text = " ".join(str(word[4]) for word in line[start:end])
                name = _ocr_name(text)
                # ratio <= 200 * min(len(a), len(b)) / (len(a) + len(b)).
                # Chuỗi dài hơn giới hạn này không thể đạt ngưỡng, kể cả match hoàn hảo.
                if len(name) > maximum:
                    break
                if len(name) < 10:
                    continue
                for pattern, target in targets:
                    score = similarity(name, target)
                    # Suffix brand là bắt buộc; không match mọi câu 'tài liệu ôn thi'.
                    if similarity(name[-3:], target[-3:]) < 65:
                        continue
                    if score >= threshold and (best is None or score > best[0]):
                        best = (score, end, text, pattern)
            if best is None:
                continue
            score, end, text, pattern = best
            selected = line[start:end]
            bbox = (
                min(w[0] for w in selected),
                min(w[1] for w in selected),
                max(w[2] for w in selected),
                max(w[3] for w in selected),
            )
            matches.append(
                {"text": text, "pattern": pattern, "score": score, "bbox": bbox}
            )
            used.update(range(start, end))
    deduped: list[dict[str, Any]] = []
    for m in matches:
        if any(
            m["pattern"] == existing["pattern"]
            and m["bbox"] == existing["bbox"]
            for existing in deduped
        ):
            continue
        deduped.append(m)
    return deduped


def _detect_image_watermarks(
    image: Any,
    config: Config,
    *,
    full_page: bool = False,
    words: list[tuple[Any, ...]] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]]]:
    """Quét mọi occurrence, tách dòng/vùng, gồm watermark nghiêng mờ."""
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    if words is None:
        words = _detect_words(image, config)  # Toàn trang luôn được OCR.
    width, height = image.size
    candidates: list[dict[str, Any]] = []

    def collect(found: list[dict[str, Any]], matrix: Any, pass_name: str) -> None:
        inverse = cv2.invertAffineTransform(matrix)
        for match in found:
            x0, y0, x1, y1 = match["bbox"]
            quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            quad = cv2.transform(quad[None].astype(np.float64), inverse)[0]
            box = pymupdf.Rect(*quad.min(axis=0), *quad.max(axis=0))
            region = (
                "header"
                if box.y1 <= height * config.margin_fraction
                else "footer"
                if box.y0 >= height * (1 - config.margin_fraction)
                else "body"
            )
            if (
                not full_page
                and config.ocr_regions == "header-footer"
                and region == "body"
            ):
                continue
            duplicate = next(
                (
                    c
                    for c in candidates
                    if c["pattern"] == match["pattern"]
                    and (pymupdf.Rect(c["bbox"]) & box).get_area()
                    > min(pymupdf.Rect(c["bbox"]).get_area(), box.get_area()) * 0.5
                ),
                None,
            )
            if duplicate is not None:
                duplicate["passes"].add(pass_name)
                continue
            candidates.append(
                {
                    **match,
                    "bbox": tuple(box),
                    "quad": quad.tolist(),
                    "matrix": matrix.tolist(),
                    "ocr_bbox": match["bbox"],
                    "region": region,
                    "passes": {pass_name},
                }
            )

    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    threshold = max(config.fuzzy_threshold, config.ocr_confidence)
    collect(_ocr_line_matches(words, threshold), identity, "full")
    for region, top, bottom in (
        ("header", 0, round(height * config.margin_fraction)),
        ("footer", round(height * (1 - config.margin_fraction)), height),
    ):
        crop = image.crop((0, top, width, bottom))
        for name, variant in (
            ("normal", crop),
            ("contrast", ImageOps.autocontrast(crop.convert("L"))),
        ):
            crop_words = _detect_words(variant, config)
            collect(
                _ocr_line_matches(crop_words, threshold),
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -float(top)]]),
                f"{region}-{name}",
            )
    if full_page or config.ocr_regions == "all":
        gray = np.array(image.convert("L"))
        # Kéo nét nhạt về đen để OCR thấy watermark. Chỉ dùng để nhận diện.
        enhanced = np.clip((gray.astype(float) - 155) * 255 / 90, 0, 255).astype(
            "uint8"
        )
        kernel = max(9, round(config.ocr_dpi / 7))
        background = cv2.morphologyEx(
            gray, cv2.MORPH_CLOSE, np.ones((kernel, kernel), "uint8")
        )
        contrast = background.astype(float) - gray
        pale = (255 - np.clip(contrast * 8, 0, 255)).astype("uint8")
        pale[(gray < 155) | (contrast < 3)] = 255
        for angle in (0, -45, -50, 45, 50):
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
            corners = cv2.transform(
                np.array([[[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]]]),
                matrix,
            )[0]
            low, high = corners.min(axis=0), corners.max(axis=0)
            matrix[:, 2] -= low
            rotated = cv2.warpAffine(
                enhanced if angle == 0 else pale,
                matrix,
                tuple(np.ceil(high - low).astype(int)),
                borderValue=255,
            )
            detection_dpi = min(config.ocr_dpi, 200)
            scale = detection_dpi / config.ocr_dpi
            detection_image = Image.fromarray(rotated)
            if scale != 1:
                detection_image = detection_image.resize(
                    (round(rotated.shape[1] * scale), round(rotated.shape[0] * scale)),
                    Image.Resampling.LANCZOS,
                )
            rotated_words = _detect_words(
                detection_image, replace(config, ocr_dpi=detection_dpi)
            )
            sx = rotated.shape[1] / detection_image.width
            sy = rotated.shape[0] / detection_image.height
            rotated_words = [
                (w[0] * sx, w[1] * sy, w[2] * sx, w[3] * sy, *w[4:])
                for w in rotated_words
            ]
            collect(
                _ocr_line_matches(rotated_words, threshold), matrix, f"contrast-{angle}"
            )
        # Xác nhận riêng crop đã xoay: OCR toàn trang thường chỉ đọc được một góc.
        for candidate in list(candidates):
            if len(candidate["passes"]) >= 2:
                continue
            matrix = np.array(candidate["matrix"], dtype=float)
            x0, y0, x1, y1 = candidate["ocr_bbox"]
            if candidate["region"] == "header" and y1 - y0 > 70:
                y1 = y0 + 55
            padding = max(12, round(config.ocr_dpi / 10))
            matrix[:, 2] -= (int(x0) - padding, int(y0) - padding)
            source_img = pale if candidate["region"] == "body" else enhanced
            crop = cv2.warpAffine(
                source_img,
                matrix,
                (
                    int(np.ceil(x1 - x0)) + 2 * padding,
                    int(np.ceil(y1 - y0)) + 2 * padding,
                ),
                borderValue=255,
            )
            crop_words = _detect_words(Image.fromarray(crop), config)
            collect(_ocr_line_matches(crop_words, threshold), matrix, "isolated-crop")
    return candidates, words


def _safe_watermark_mask(
    image: Any, candidate: dict[str, Any], words: list[tuple[Any, ...]], config: Config
) -> tuple[Any | None, tuple[int, ...] | None, str]:
    """Chỉ lấy nét watermark cô lập trên nền phẳng; không inpaint hay dựng lại chữ."""
    import cv2
    import numpy as np

    if len(candidate["passes"]) < 2:
        return None, None, "Chưa có hai lượt OCR nhận diện đồng thuận"
    if candidate["score"] < config.fuzzy_threshold:
        return (
            None,
            None,
            f"Fuzzy match dưới {config.fuzzy_threshold:.0f}%; chỉ nhận diện, chưa cho phép xóa",
        )
    if re.search(r"[=+*^<>∑∫√π]", candidate["text"]):
        return None, None, "OCR chứa ký hiệu có thể thuộc công thức"
    rgb = np.array(image.convert("RGB"))
    matrix = np.array(candidate["matrix"], dtype=float)
    x0, y0, x1, y1 = candidate["ocr_bbox"]
    # Bbox lớp OCR có thể hụt nét cuối do metric font thay thế của Tesseract.
    # Lấy thêm ngữ cảnh và bắt buộc biên ngoài trắng/phẳng trước khi chấp nhận.
    if candidate["region"] in ("header", "footer"):
        padding_y = min(4, max(2, round((y1 - y0) * 0.08)))
        padding_x = max(8, round((y1 - y0) * 0.4))
        left, top = int(x0) - padding_x, max(0, int(y0) - padding_y)
        right, bottom = (
            int(np.ceil(x1)) + padding_x,
            min(rgb.shape[0], int(np.ceil(y1)) + padding_y),
        )
    else:
        padding = max(8, round((y1 - y0) * 0.4))
        left, top = int(x0) - padding, int(y0) - padding
        right, bottom = int(np.ceil(x1)) + padding, int(np.ceil(y1)) + padding
    matrix[:, 2] -= (left, top)
    patch = cv2.warpAffine(
        rgb, matrix, (right - left, bottom - top), borderValue=(255, 255, 255)
    )
    border = np.concatenate(
        (
            patch[:2].reshape(-1, 3),
            patch[-2:].reshape(-1, 3),
            patch[:, :2].reshape(-1, 3),
            patch[:, -2:].reshape(-1, 3),
        )
    )
    background = np.median(border, axis=0)
    if (np.max(abs(border.astype(float) - background), axis=1) > 10).mean() > 0.08:
        return None, None, "Watermark chạm nét khác hoặc nền không đồng nhất"
    if background.min() < 200:
        return None, None, "Nền tối, không đủ bằng chứng để tách nét"
    difference = background - patch.astype(float)
    foreground = np.max(abs(difference), axis=2) > 6
    if not foreground.any():
        return None, None, "Không tách được nét watermark"
    if candidate["region"] == "body":
        # Một nét tối/màu trong vùng có thể là công thức mà OCR không đọc được.
        ink = difference[foreground]
        if ink.max() > 110 or (ink.max(axis=1) - ink.min(axis=1)).max() > 18:
            return (
                None,
                None,
                "Vùng nội dung có nét tối/màu; có thể giao chữ hoặc công thức",
            )
    for word in words:
        if candidate["region"] in ("header", "footer"):
            w_mid_y = (word[1] + word[3]) / 2
            if w_mid_y < candidate["ocr_bbox"][1] or w_mid_y > candidate["ocr_bbox"][3]:
                continue
        points = np.array(
            [
                [
                    [word[0], word[1]],
                    [word[2], word[1]],
                    [word[2], word[3]],
                    [word[0], word[3]],
                ]
            ],
            dtype=float,
        )
        transformed = cv2.transform(points, matrix)[0]
        box = pymupdf.Rect(*transformed.min(axis=0), *transformed.max(axis=0))
        if not box.intersects(
            pymupdf.Rect(2, 2, patch.shape[1] - 2, patch.shape[0] - 2)
        ):
            continue
        # Token của watermark có thể tách thành nhiều từ; không cho token khác lọt vào.
        token = _ocr_name(str(word[4]))
        if not token:
            continue
        is_wm = token in _ocr_name(candidate["text"]) or _ocr_name(candidate["text"]) in token
        if not is_wm:
            for p in WATERMARK_PATTERNS:
                target = _ocr_name(p)
                if similarity(token, target) >= 65 or any(a in token for a in _required_anchors(p)):
                    is_wm = True
                    break
        if not is_wm:
            return None, None, f"Giao với token nội dung: {word[4]!r}"
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground.astype("uint8"), 8
    )
    for component in range(1, count):
        x, y, w, h, _area = stats[component]
        if _area > 20:
            if (
                candidate["region"] in ("header", "footer")
                and h < patch.shape[0] - 2
                and x > 1
                and x + w < patch.shape[1] - 1
            ):
                continue
            if (
                x <= 1
                or y <= 1
                or x + w >= patch.shape[1] - 1
                or y + h >= patch.shape[0] - 1
            ):
                return None, None, "Nét vượt khỏi vùng OCR, chưa tách biệt với nội dung"
    corners = np.array(
        [
            [
                [1.0, 1.0],
                [patch.shape[1] - 2.0, 1.0],
                [patch.shape[1] - 2.0, patch.shape[0] - 2.0],
                [1.0, patch.shape[0] - 2.0],
            ]
        ]
    )
    polygon = cv2.transform(corners, cv2.invertAffineTransform(matrix))[0]
    region_mask = np.zeros(rgb.shape[:2], dtype="uint8")
    cv2.fillConvexPoly(region_mask, np.rint(polygon).astype("int32"), 1)
    # Chỉ sửa pixel khác nền trong vùng được duyệt. Không phủ trắng cả bbox.
    mask = region_mask.astype(bool) & (
        np.max(abs(rgb.astype(float) - background), axis=2) > 6
    )
    # Viền opaque 2 pixel ngăn watermark hiện lại khi renderer nội suy ở zoom khác.
    mask = cv2.dilate(mask.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)
    mask &= region_mask.astype(bool)
    return (
        mask,
        tuple(int(v) for v in background),
        "Nét cô lập, nền phẳng, OCR đồng thuận",
    )


def _add_ocr_layer(
    page: Any, image: Any, config: Config, *, data: bytes | None = None
) -> None:
    if data is None:
        data, _ = _ocr_image(image, config)
    with pymupdf.open("pdf", data) as ocr:
        if not ocr[0].get_text().strip():
            if image.convert("L").getextrema()[0] < 200:
                raise ValueError(f"OCR không đọc được nội dung trang {page.number + 1}")
            return
        for info in ocr[0].get_images():
            ocr[0].delete_image(info[0])
        page.show_pdf_page(page.rect, ocr, 0)


def _prepare_scan_page(job: tuple[Any, ...]) -> tuple[dict[str, Any], list[Any]]:
    """CPU work riêng từng process; không chia sẻ Document giữa các luồng."""
    import cv2
    import numpy as np
    from PIL import Image

    source, index, config, scratch = job
    cv2.setNumThreads(1)
    with pymupdf.open(source) as document:
        pixmap = document[index].get_pixmap(
            dpi=config.ocr_dpi, colorspace=pymupdf.csRGB, alpha=False, annots=False
        )
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    original = np.array(image)
    np.save(scratch / f"before-{index}.npy", original, allow_pickle=False)
    candidates, words = _detect_image_watermarks(image, config)
    page_report: dict[str, Any] = {"page": index + 1, "watermarks": [], "remaining": []}
    edited = original.copy()
    approved = np.zeros(original.shape[:2], dtype=bool)
    for candidate in candidates:
        mask, background, reason = _safe_watermark_mask(image, candidate, words, config)
        safe = mask is not None and config.remove_image_watermarks
        if safe:
            edited[mask] = background
            approved |= mask
        entry = {
            key: candidate[key]
            for key in ("text", "pattern", "score", "bbox", "region")
        }
        entry.update(
            {"passes": sorted(candidate["passes"]), "removed": safe, "reason": reason}
        )
        page_report["watermarks"].append(entry)
    counts = {
        region: sum(c["region"] == region for c in candidates)
        for region in ("header", "footer", "body")
    }
    page_report["counts"] = counts
    if config.expected_watermarks is not None:
        expected = dict(zip(("header", "footer", "body"), config.expected_watermarks))
        if counts != expected:
            page_report["count_mismatch"] = {"expected": expected, "found": counts}
    # NPY tránh nén/giải nén PNG nhiều lần, nhưng vẫn so sánh từng pixel.
    np.save(scratch / f"expected-{index}.npy", edited, allow_pickle=False)
    np.save(scratch / f"mask-{index}.npy", approved, allow_pickle=False)
    data, post_words = _ocr_image(Image.fromarray(edited), config)
    (scratch / f"ocr-{index}.pdf").write_bytes(data)
    return page_report, post_words


def _verify_scan_page(job: tuple[Any, ...]) -> tuple[int, list[dict[str, Any]]]:
    import cv2
    import numpy as np
    from PIL import Image

    source, destination, index, config, scratch, post_words = job
    cv2.setNumThreads(1)
    with pymupdf.open(source) as before, pymupdf.open(destination) as after:
        page = after[index]
        if (
            tuple(page.rect) != tuple(before[index].rect)
            or page.rotation != before[index].rotation
        ):
            raise ValueError(f"OCR làm đổi hình học trang {index + 1}")
        pixmap = page.get_pixmap(
            dpi=config.ocr_dpi, colorspace=pymupdf.csRGB, alpha=False, annots=False
        )
        actual = np.frombuffer(pixmap.samples, dtype="uint8").reshape(
            pixmap.height, pixmap.width, 3
        )
        if post_words is None:
            original = before[index].get_pixmap(
                dpi=config.ocr_dpi, colorspace=pymupdf.csRGB, alpha=False, annots=False
            )
            if pixmap.samples != original.samples:
                raise ValueError(f"Pixel trang không OCR bị đổi: {index + 1}")
            return index, []
    original = np.load(scratch / f"before-{index}.npy", allow_pickle=False)
    mask = np.load(scratch / f"mask-{index}.npy", allow_pickle=False)
    expected = np.load(scratch / f"expected-{index}.npy", allow_pickle=False)
    if actual.shape != original.shape:
        raise ValueError(f"OCR làm đổi kích thước raster trang {index + 1}")
    if np.any(np.any(actual != original, axis=2) & ~mask):
        raise ValueError(
            f"Pixel ngoài watermark bị đổi tại trang {index + 1}; hủy thay file gốc"
        )
    if not np.array_equal(actual, expected):
        raise ValueError(f"Mask watermark lưu sai tại trang {index + 1}")
    # Chỉ tái sử dụng OCR toàn trang SAU KHI chứng minh ảnh đã lưu giống từng pixel
    # với ảnh đã OCR. Các lượt tìm watermark bổ sung vẫn quét lại file đã lưu.
    residual, _ = _detect_image_watermarks(
        Image.fromarray(actual), config, full_page=True, words=post_words
    )
    return index, [
        {key: c[key] for key in ("text", "bbox", "region", "score")} for c in residual
    ]


def _discover_repeating_image_watermarks(
    source: Path, scan_indexes: list[int], config: Config
) -> list[dict[str, Any]]:
    """Tự động phát hiện các watermark ảnh lặp lại trên nhiều trang và xác thực bằng OCR."""
    import cv2
    import numpy as np
    from PIL import Image

    if len(scan_indexes) < 3 or not config.remove_image_watermarks:
        return []

    sample_count = min(12, len(scan_indexes))
    sample_positions = sorted(
        {
            scan_indexes[int(round(i * (len(scan_indexes) - 1) / (sample_count - 1)))]
            for i in range(sample_count)
        }
    )
    template_dpi = min(config.ocr_dpi, 200)
    imgs: list[Any] = []
    tw = th = 0
    with pymupdf.open(source) as document:
        for idx in sample_positions:
            pix = document[idx].get_pixmap(
                dpi=template_dpi,
                colorspace=pymupdf.csRGB,
                alpha=False,
                annots=False,
            )
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, 3
            )
            if not tw:
                th, tw = arr.shape[:2]
            elif arr.shape[:2] != (th, tw):
                arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
            imgs.append(arr)

    max_gray = np.stack(imgs, axis=0).max(axis=0).mean(axis=2)
    wm_raw = max_gray < 247
    if not wm_raw.any():
        return []

    kernel_size = max(15, round(template_dpi * 0.175) | 1)
    dilated = cv2.dilate(
        wm_raw.astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8)
    )
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(dilated)
    threshold = max(config.fuzzy_threshold, config.ocr_confidence)
    templates: list[dict[str, Any]] = []
    for comp in range(1, count):
        x, y, w, h, area = stats[comp]
        if area < 400 or w < 40 or h < 10:
            continue
        pad_ocr = max(16, round(template_dpi * 0.12))
        ox0, oy0 = max(0, x - pad_ocr), max(0, y - pad_ocr)
        ox1, oy1 = min(tw, x + w + pad_ocr), min(th, y + h + pad_ocr)
        crop_gray = max_gray[oy0:oy1, ox0:ox1]
        enhanced = np.clip((crop_gray - 160.0) * 255.0 / 88.0, 0, 255).astype(np.uint8)
        matched: dict[str, Any] | None = None
        for angle in (0, -45, -50, 45, 50):
            ch, cw = enhanced.shape[:2]
            if angle == 0:
                rotated = enhanced
            else:
                mat = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0)
                corners = cv2.transform(
                    np.array([[[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, ch]]]), mat
                )[0]
                low, high = corners.min(axis=0), corners.max(axis=0)
                mat[:, 2] -= low
                rotated = cv2.warpAffine(
                    enhanced,
                    mat,
                    tuple(np.ceil(high - low).astype(int)),
                    borderValue=255,
                )
            words = _detect_words(
                Image.fromarray(rotated), replace(config, ocr_dpi=template_dpi)
            )
            found = _ocr_line_matches(words, threshold)
            if found:
                matched = found[0]
                break
        if matched is None:
            continue

        region = (
            "header"
            if (y + h) <= th * config.margin_fraction
            else "footer"
            if y >= th * (1 - config.margin_fraction)
            else "body"
        )
        if config.ocr_regions == "header-footer" and region == "body":
            continue

        pad_patch = max(8, round(template_dpi * 0.06))
        px0, py0 = max(0, x - pad_patch), max(0, y - pad_patch)
        px1, py1 = min(tw, x + w + pad_patch), min(th, y + h + pad_patch)
        templates.append(
            {
                "norm_rect": (px0 / tw, py0 / th, px1 / tw, py1 / th),
                "stroke_mask": wm_raw[py0:py1, px0:px1].astype(np.uint8),
                "region": region,
                "text": matched["text"],
                "pattern": matched["pattern"],
                "score": matched["score"],
            }
        )
    return templates


def _inpaint_scan_page_job(
    job: tuple[Path, int, int, list[dict[str, Any]]]
) -> tuple[int, list[tuple[tuple[float, float, float, float], bytes, bytes]]]:
    """Render trang 1 lần duy nhất trong worker, inpaint các vùng mẫu và trả về patch PNG."""
    import cv2
    import numpy as np

    source, index, ocr_dpi, templates = job
    cv2.setNumThreads(1)
    dilate_k = max(3, round(ocr_dpi / 45) | 1)
    kernel = np.ones((dilate_k, dilate_k), np.uint8)
    overlays: list[tuple[tuple[float, float, float, float], bytes, bytes]] = []

    with pymupdf.open(source) as document:
        page = document[index]
        pw, ph = page.rect.width, page.rect.height
        pix = page.get_pixmap(
            dpi=ocr_dpi, colorspace=pymupdf.csRGB, alpha=False, annots=False
        )
        full_img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        img_h, img_w = full_img.shape[:2]

    for tmpl in templates:
        nx0, ny0, nx1, ny1 = tmpl["norm_rect"]
        x0 = max(0, int(np.floor(nx0 * img_w)))
        y0 = max(0, int(np.floor(ny0 * img_h)))
        x1 = min(img_w, int(np.ceil(nx1 * img_w)))
        y1 = min(img_h, int(np.ceil(ny1 * img_h)))
        if x1 <= x0 or y1 <= y0:
            continue
        patch = full_img[y0:y1, x0:x1].copy()
        stroke_mask = cv2.resize(
            tmpl["stroke_mask"],
            (x1 - x0, y1 - y0),
            interpolation=cv2.INTER_NEAREST,
        )
        stroke_mask = cv2.dilate(stroke_mask, kernel)
        if tmpl["region"] == "body":
            patch_gray = patch.mean(axis=2)
            stroke_mask[patch_gray < 175] = 0
        if not stroke_mask.any():
            continue
        cleaned = cv2.inpaint(patch, stroke_mask * 255, 3, cv2.INPAINT_TELEA)
        overlay = pymupdf.Pixmap(
            pymupdf.csRGB, x1 - x0, y1 - y0, cleaned.tobytes(), False
        )
        alpha = pymupdf.Pixmap(
            pymupdf.csGRAY,
            x1 - x0,
            y1 - y0,
            (stroke_mask * 255).astype(np.uint8).tobytes(),
            False,
        )
        clip_rect = (
            x0 / img_w * pw,
            y0 / img_h * ph,
            x1 / img_w * pw,
            y1 / img_h * ph,
        )
        overlays.append((clip_rect, overlay.tobytes("png"), alpha.tobytes("png")))
    return index, overlays


def clean_scan_pdf_with_templates(
    source: Path,
    destination: Path,
    config: Config,
    scan_indexes: list[int],
    templates: list[dict[str, Any]],
) -> int:
    """Tẩy watermark ảnh lặp lại song song bằng inpainting đúng nét chữ (nhanh, không nhúng OCR)."""
    from contextlib import nullcontext

    workers = min(config.workers, max(1, len(scan_indexes)))
    jobs = [(source, index, config.ocr_dpi, templates) for index in scan_indexes]
    total_removed = 0
    total_pages = len(scan_indexes)

    with (
        ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext(None)
    ) as pool:
        results = (
            pool.map(_inpaint_scan_page_job, jobs)
            if pool
            else map(_inpaint_scan_page_job, jobs)
        )
        with pymupdf.open(source) as document:
            for pos, (index, overlays) in enumerate(results, 1):
                page = document[index]
                for clip_tuple, overlay_png, alpha_png in overlays:
                    page.insert_image(
                        pymupdf.Rect(*clip_tuple),
                        stream=overlay_png,
                        mask=alpha_png,
                        keep_proportion=False,
                    )
                    total_removed += 1
                if pos == total_pages or pos % 50 == 0:
                    print(
                        f"  [INPAINT] Đã xử lý {pos}/{total_pages} trang ({workers} worker)",
                        flush=True,
                    )
            document.save(destination, garbage=4, deflate=True)
    return total_removed


def process_scan_pdf(
    source: Path, destination: Path, config: Config, indexes: list[int], scratch: Path
) -> dict[str, Any]:
    """OCR song song theo trang; ghi PDF và thay file gốc vẫn theo luồng cũ."""
    import numpy as np
    from contextlib import nullcontext
    from PIL import Image

    _check_ocr_runtime(config)
    workers = min(config.workers, max(1, len(indexes)))
    report: dict[str, Any] = {
        "pages": [],
        "ocr_pages": len(indexes),
        "removed": 0,
        "remaining": 0,
        "clean": True,
        "verification": "OCR nhiều lượt + so sánh pixel ngoài mask",
        "ocr_dpi": config.ocr_dpi,
        "ocr_language": config.ocr_language,
        "detection_regions": config.ocr_regions,
        "workers": workers,
        "method": "Overlay pixel lossless; giữ ảnh nguồn trong PDF, không phải secure redaction",
        "limitations": "OCR không chứng minh được không còn watermark chưa nhận diện",
    }
    started = time.perf_counter()
    jobs = [(source, index, config, scratch) for index in indexes]
    with (
        ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext(None)
    ) as pool:
        prepared = (
            pool.map(_prepare_scan_page, jobs)
            if pool
            else map(_prepare_scan_page, jobs)
        )
        ocr_words = {}
        with pymupdf.open(source) as document:
            report["all_scan"] = len(indexes) == document.page_count
            for page_report, post_words in prepared:
                index = page_report["page"] - 1
                page = document[index]
                print(f"  [OCR] Trang {index + 1}/{len(document)}: {workers} worker")
                for entry in page_report["watermarks"]:
                    print(
                        f"  [{'MASK' if entry['removed'] else 'REVIEW'}] "
                        f"{entry['region']}: {entry['text']!r} - {entry['reason']}"
                    )
                report["removed"] += sum(
                    item["removed"] for item in page_report["watermarks"]
                )
                if "count_mismatch" in page_report:
                    report["clean"] = False
                edited = np.load(scratch / f"expected-{index}.npy", allow_pickle=False)
                approved = np.load(scratch / f"mask-{index}.npy", allow_pickle=False)
                height, width = edited.shape[:2]
                if approved.any():
                    # RGB và alpha riêng để không sinh viền đen trên Poppler.
                    overlay = pymupdf.Pixmap(
                        pymupdf.csRGB, width, height, edited.tobytes(), False
                    )
                    alpha = pymupdf.Pixmap(
                        pymupdf.csGRAY,
                        width,
                        height,
                        (approved.astype("uint8") * 255).tobytes(),
                        False,
                    )
                    page.insert_image(
                        page.rect,
                        stream=overlay.tobytes("png"),
                        mask=alpha.tobytes("png"),
                        keep_proportion=False,
                    )
                _add_ocr_layer(
                    page,
                    Image.fromarray(edited),
                    config,
                    data=(scratch / f"ocr-{index}.pdf").read_bytes(),
                )
                ocr_words[index] = post_words
                report["pages"].append(page_report)
            document.save(destination, garbage=4, deflate=True)
        with pymupdf.open(source) as before, pymupdf.open(destination) as after:
            if before.page_count != after.page_count:
                raise ValueError("OCR làm đổi số trang")
            verification_jobs = [
                (source, destination, index, config, scratch, ocr_words.get(index))
                for index in range(after.page_count)
            ]
        checked = (
            pool.map(_verify_scan_page, verification_jobs)
            if pool
            else map(_verify_scan_page, verification_jobs)
        )
        pages = {item["page"] - 1: item for item in report["pages"]}
        for index, residual in checked:
            if index not in pages:
                continue
            print(f"  [VERIFY OCR] Trang {index + 1}: pixel + OCR toàn trang")
            page_report = pages[index]
            page_report["remaining"] = residual
            unresolved = sum(not item["removed"] for item in page_report["watermarks"])
            remaining = max(len(residual), unresolved)
            report["remaining"] += remaining
            page_report["pixels_preserved"] = True
            if remaining:
                report["clean"] = False
    report["scan_seconds"] = round(time.perf_counter() - started, 4)
    report["scan_pages_per_second"] = round(
        len(indexes) / max(report["scan_seconds"], 0.0001), 4
    )
    return report


def unlock_to_source(original: Path, unlocked: Path) -> bool:
    """Mở không password và lưu không encryption/restriction."""
    with pikepdf.open(original) as pdf:
        restricted = bool(getattr(pdf, "is_encrypted", False))
        pdf.save(unlocked, encryption=False)
    return restricted


def validate_pdf(
    path: Path,
    expected_pages: int,
    threshold: float,
    expect_clean: bool,
    expected_inventory: list[Counter[Any]] | None = None,
) -> None:
    """Xác nhận PDF sạch và mọi glyph ngoài watermark còn nguyên."""
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("Temporary PDF không tồn tại hoặc rỗng")
    with pikepdf.open(path) as pdf:
        if len(pdf.pages) != expected_pages:
            raise ValueError(f"Page count đổi: {expected_pages} thành {len(pdf.pages)}")
    with pymupdf.open(path) as document:
        if document.page_count != expected_pages:
            raise ValueError("PyMuPDF báo page count không hợp lệ")
        if expect_clean and find_watermark_spans(
            document, threshold, report_pages=False
        ):
            raise ValueError("Text watermark vẫn còn sau khi sửa content stream")
        if expected_inventory is not None:
            actual_inventory = _character_inventory(document)
            if actual_inventory != expected_inventory:
                missing = sum(
                    (expected - actual).total()
                    for expected, actual in zip(
                        expected_inventory, actual_inventory, strict=True
                    )
                )
                added = sum(
                    (actual - expected).total()
                    for expected, actual in zip(
                        expected_inventory, actual_inventory, strict=True
                    )
                )
                raise ValueError(
                    "Kiểm tra bảo toàn chữ thất bại: "
                    f"mất {missing} glyph, phát sinh {added} glyph"
                )


def _unique_backup_path(original: Path) -> Path:
    preferred = original.with_name(original.name + ".bak")
    if not preferred.exists():
        return preferred
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    candidate = original.with_name(f"{original.name}.{timestamp}.bak")
    counter = 1
    while candidate.exists():
        candidate = original.with_name(f"{original.name}.{timestamp}.{counter}.bak")
        counter += 1
    return candidate


def _atomic_replace(source: Path, destination: Path) -> None:
    for attempt in range(REPLACE_RETRIES):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt + 1 == REPLACE_RETRIES:
                raise
            print(
                f"  [REPLACE] File đang bị khóa, thử lại ({attempt + 1}/{REPLACE_RETRIES})"
            )
            time.sleep(1)


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _cache_fingerprint(config: Config) -> str:
    settings = asdict(config)
    for option in ("workers", "use_cache"):
        settings.pop(option)
    payload = {
        "settings": settings,
        "script": _file_hash(Path(__file__)),
        "pymupdf": pymupdf.VersionBind,
        "pikepdf": pikepdf.__version__,
        "languages": {
            language: _file_hash(
                Path(_tessdata_path(config)) / f"{language}.traineddata"
            )
            for language in config.ocr_language.split("+")
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _cached_pdf_result(original: Path, config: Config) -> FileResult | None:
    if not config.use_cache or config.dry_run:
        return None
    try:
        report = json.loads(
            original.with_name(original.name + ".watermark-report.json").read_text(
                encoding="utf-8"
            )
        )
        cache = report["cache"]
        output = Path(report["output"]).resolve()
        if output.parent != original.resolve().parent:
            return None
        if cache["fingerprint"] != _cache_fingerprint(config):
            return None
        if (
            _file_hash(original) != cache["input_sha256"]
            or _file_hash(output) != cache["output_sha256"]
        ):
            return None
        if not report["pages"] or not all(
            isinstance(page, dict) and page.get("pixels_preserved") is True
            for page in report["pages"]
        ):
            return None
        print(f"  [CACHE] Dùng kết quả đã kiểm chứng: {output.name}")
        return FileResult(
            "skipped" if report["clean"] else "review",
            watermarks_remaining=report["remaining"],
            cached_pages=report["ocr_pages"],
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def process_pdf(original: Path, config: Config) -> FileResult:
    cached = _cached_pdf_result(original, config)
    if cached is not None:
        return cached
    workspace = tempfile.TemporaryDirectory(prefix=".__pdf__", dir=original.parent)
    scratch = Path(workspace.name)
    unlocked = scratch / "unlock.pdf"
    cleaned = scratch / "clean.pdf"
    backup: Path | None = None
    try:
        input_hash = _file_hash(original)
        print("  [UNLOCK] Inspecting PDF restrictions...")
        restricted = unlock_to_source(original, unlocked)
        print(
            "  [UNLOCK] Removing PDF restrictions..."
            if restricted
            else "  [UNLOCK] No restrictions detected"
        )

        expected_inventory: list[Counter[Any]] | None = None
        with pymupdf.open(unlocked) as document:
            expected_pages = document.page_count
            matches = find_watermark_spans(document, config.fuzzy_threshold)
            for match in matches:
                print(
                    f"  [MATCH] Page {match.page_number}: {match.text!r} ({match.score:.1f}%)"
                )

            if matches and config.remove_text_watermarks:
                expected_inventory = _expected_inventory(document, matches)
            else:
                expected_inventory = _character_inventory(document)
            matched_pages = {m.page_number - 1 for m in matches}
            raw_scan_indexes = scan_page_indexes(document)
            recoverable_pages = (
                find_recoverable_quickpdf_pages(unlocked)
                if raw_scan_indexes and config.remove_image_watermarks
                else []
            )
            if recoverable_pages:
                print(
                    f"  [RECOVER] Phát hiện {len(recoverable_pages)} trang có ảnh gốc sạch ẩn (không cần OCR)"
                )
            recoverable_set = set(recoverable_pages)
            scan_indexes = [
                idx
                for idx in raw_scan_indexes
                if idx not in matched_pages and idx not in recoverable_set
            ]
            all_scan = bool(scan_indexes) and len(scan_indexes) == expected_pages
            needs_ocr = (
                not matches
                and bool(scan_indexes)
                and (all_scan or config.enable_ocr_fallback)
            )
            if needs_ocr:
                print(
                    f"  [SCAN] {'Toàn bộ PDF' if all_scan else 'PDF hỗn hợp'}: {len(scan_indexes)} trang scan"
                )

            needs_write = (
                restricted
                or (matches and config.remove_text_watermarks)
                or bool(recoverable_pages)
                or needs_ocr
            )
            if config.dry_run:
                print("  DRY RUN: No changes written.")
                return FileResult("skipped", 0, int(restricted))
            if not needs_write:
                return FileResult("skipped")

        if matches and config.remove_text_watermarks:
            command_matches = remove_text_watermark_commands(
                unlocked, cleaned, config.fuzzy_threshold
            )
            removed = len(matches)
            print(
                f"  [REMOVE] {removed} watermark(s), "
                f"{command_matches} text command match(es)"
            )
        else:
            removed = 0
            qpdf_blocks, qpdf_links, qpdf_meta = strip_quickpdf_watermark_overlays(
                unlocked, cleaned, config.fuzzy_threshold
            )
            if qpdf_blocks or qpdf_links or qpdf_meta:
                removed += qpdf_blocks
                print(
                    f"  [QUICKPDF] Đã dọn {qpdf_blocks} khối overlay, "
                    f"{qpdf_links} link, {qpdf_meta} metadata"
                )
            else:
                shutil.copy2(unlocked, cleaned)

        if recoverable_pages:
            recovered_pdf = scratch / "recovered.pdf"
            recovered_count, removed_links = recover_quickpdf_original_images(
                cleaned, recovered_pdf, config.fuzzy_threshold
            )
            if recovered_count:
                cleaned = recovered_pdf
                removed += recovered_count
                link_note = f", xóa {removed_links} link watermark" if removed_links else ""
                print(
                    f"  [RECOVER] Đã khôi phục {recovered_count} trang ảnh gốc sạch{link_note}"
                )

        validate_pdf(
            cleaned,
            expected_pages,
            config.fuzzy_threshold,
            bool(matches and config.remove_text_watermarks),
            expected_inventory,
        )

        # Kiểm tra lại các trang scan sau khi đã gỡ lớp text watermark (trường hợp có cả 2 lớp).
        post_scan_indexes = scan_indexes
        if matches and config.remove_text_watermarks and config.remove_image_watermarks:
            with pymupdf.open(cleaned) as post_doc:
                post_scan_indexes = [
                    idx
                    for idx in scan_page_indexes(post_doc)
                    if idx not in recoverable_set
                ]

        template_cleaned = False
        if (
            len(post_scan_indexes) >= 3
            and config.remove_image_watermarks
            and config.expected_watermarks is None
        ):
            print(
                f"  [TEMPLATE] Đang dò mẫu watermark lặp lại trên {len(post_scan_indexes)} trang scan..."
            )
            templates = _discover_repeating_image_watermarks(
                cleaned, post_scan_indexes, config
            )
            if templates:
                for tmpl in templates:
                    print(
                        f"  [TEMPLATE] {tmpl['region']}: {tmpl['text']!r} ({tmpl['score']:.1f}%)"
                    )
                inpaint_output = scratch / "inpaint.pdf"
                inpainted = clean_scan_pdf_with_templates(
                    cleaned, inpaint_output, config, post_scan_indexes, templates
                )
                validate_pdf(inpaint_output, expected_pages, config.fuzzy_threshold, False)
                cleaned = inpaint_output
                removed += inpainted
                template_cleaned = True
                needs_ocr = False

        scan_report = None
        if needs_ocr and not template_cleaned:
            ocr_output = scratch / "ocr.pdf"
            scan_report = process_scan_pdf(
                cleaned, ocr_output, config, scan_indexes, scratch
            )
            validate_pdf(ocr_output, expected_pages, config.fuzzy_threshold, False)
            cleaned = ocr_output
            if _file_hash(original) != input_hash:
                raise ValueError("PDF nguồn đã đổi trong lúc xử lý; hủy thay file gốc")
            report_path = original.with_name(original.name + ".watermark-report.json")
            scan_report["source"] = str(original.resolve())
            if config.use_cache:
                scan_report["cache"] = {
                    "fingerprint": _cache_fingerprint(config),
                    "input_sha256": input_hash,
                    "output_sha256": _file_hash(cleaned),
                }
            if not scan_report["clean"]:
                review = original.with_name(original.stem + ".__review__.pdf")
                counter = 1
                while review.exists():
                    review = original.with_name(
                        original.stem + f".__review__.{counter}.pdf"
                    )
                    counter += 1
                _atomic_replace(cleaned, review)
                scan_report["output"] = str(review.resolve())
                scan_report["original_replaced"] = False
            else:
                scan_report["output"] = str(original.resolve())
                scan_report["original_replaced"] = False
            report_temp = scratch / "report.json"
            report_temp.write_text(
                json.dumps(scan_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            _atomic_replace(report_temp, report_path)
            if not scan_report["clean"]:
                print(f"  [REVIEW] Giữ nguyên bản gốc. PDF OCR: {review.name}")
                print(f"  [REPORT] {report_path.name}")
                return FileResult(
                    "review",
                    removed + scan_report["removed"],
                    0,
                    len(scan_indexes),
                    scan_report["remaining"],
                )
            removed += scan_report["removed"]
        print("  [VALIDATE] OK")
        if config.create_backup:
            backup = _unique_backup_path(original)
            shutil.copy2(original, backup)
            print(f"  [BACKUP] Created: {backup.name}")
        _atomic_replace(cleaned, original)
        if scan_report is not None:
            scan_report["original_replaced"] = True
            if "cache" in scan_report:
                scan_report["cache"]["input_sha256"] = scan_report["cache"][
                    "output_sha256"
                ]
            report_temp.write_text(
                json.dumps(scan_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            _atomic_replace(report_temp, report_path)
        print("  [REPLACE] Original replaced")
        if backup is not None and not config.keep_backup:
            backup.unlink(missing_ok=True)
        return FileResult(
            "success", removed, int(restricted), len(scan_indexes) if needs_ocr else 0
        )
    except pikepdf.PasswordError:
        print("  [SKIP] Cannot open PDF because a user/open password is required")
        return FileResult("skipped")
    except (pikepdf.PdfError, RuntimeError, OSError, ValueError) as exc:
        print(f"  [ERROR] {type(exc).__name__}: {exc}")
        return FileResult("failed")
    finally:
        workspace.cleanup()


def run_self_test() -> None:
    positives = (
        "Học online tại Mapstudy",
        "Học  online   tại  Mapstudy",
        "Học online tại: Mapstudy",
        "Hoc online tai Mapstudy",
        "HOC ONLINE TAI MAPSTUDY",
        "Học online tai Mapstudy",
        "Thầy Vũ Ngọc Anh - VNA",
        "Thầy Vũ Ngọc Anh – VNA",
        "Thầy Vũ Ngọc Anh VNA",
        "Thay Vu Ngoc Anh - VNA",
        "THẦY VŨ NGỌC ANH - VNA",
        "Thầy  Vũ  Ngọc  Anh  -  VNA",
        "Thây Vũ Ngọc Anh - VNA",
    )
    negatives = (
        "Học online tại nhà",
        "Thầy giáo hướng dẫn",
        "Tài liệu ôn tập",
        "Vũ Ngọc Anh",
        "Mapstudy",
        "Tài Liệu Ôn Thi Group",
        "https://TaiLieuOnThi.Net",
    )
    for text in positives:
        assert is_watermark_text(text), f"Không nhận diện: {text!r}"
    for text in negatives:
        assert not is_watermark_text(text), f"False positive: {text!r}"
    assert normalize_for_matching("Học online tại Mapstudy") == "hoconlinetaimapstudy"
    assert normalize_for_matching("Thầy Vũ Ngọc Anh - VNA") == "thayvungocanhvna"
    assert _watermark_only_count("Học online tại Mapstudy", FUZZY_THRESHOLD) == 1
    assert _watermark_only_count("Thầy Vũ Ngọc Anh - VNA", FUZZY_THRESHOLD) == 1
    assert _watermark_only_count("Nội dung Học online tại Mapstudy", FUZZY_THRESHOLD) == 0
    assert _watermark_only_count("Thầy Vũ Ngọc Anh - VNA!", FUZZY_THRESHOLD) == 0
    instructions = [
        pikepdf.ContentStreamInstruction([], pikepdf.Operator("BT")),
        pikepdf.ContentStreamInstruction(
            [pikepdf.String(b"Hoc online tai Mapstudy")], pikepdf.Operator("Tj")
        ),
        pikepdf.ContentStreamInstruction([], pikepdf.Operator("ET")),
        pikepdf.ContentStreamInstruction([], pikepdf.Operator("BT")),
        pikepdf.ContentStreamInstruction(
            [pikepdf.String(b"Thay Vu Ngoc Anh - VNA")], pikepdf.Operator("Tj")
        ),
        pikepdf.ContentStreamInstruction([], pikepdf.Operator("ET")),
        pikepdf.ContentStreamInstruction([], pikepdf.Operator("BT")),
        pikepdf.ContentStreamInstruction(
            [pikepdf.String(b"Noi dung")], pikepdf.Operator("Tj")
        ),
        pikepdf.ContentStreamInstruction([], pikepdf.Operator("ET")),
    ]
    assert _blank_watermark_text_objects(instructions, FUZZY_THRESHOLD) == 2
    stream = pikepdf.unparse_content_stream(instructions)
    assert (
        b"Hoc online tai Mapstudy" not in stream
        and b"Thay Vu Ngoc Anh - VNA" not in stream
        and b"Noi dung" in stream
    )
    print(f"SELF-TEST OK: {len(positives)} positive, {len(negatives)} negative")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Auto PDF Unlocker V2 + OCR Watermark Cleaner (Mapstudy / VNA)"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="chạy test normalization/fuzzy rồi thoát",
    )
    parser.add_argument(
        "files", nargs="*", type=Path, help="PDF cần xử lý; mặc định thư mục script"
    )
    parser.add_argument(
        "--tessdata", help="Thư mục chứa vie.traineddata và eng.traineddata"
    )
    parser.add_argument(
        "--ocr-language", default="vie+eng", help="Ngôn ngữ OCR, mặc định vie+eng"
    )
    parser.add_argument("--ocr-dpi", type=int, default=OCR_DPI)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 1),
        help="Số process OCR theo trang, mặc định tối đa 6",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="OCR lại dù đã có kết quả kiểm chứng"
    )
    parser.add_argument(
        "--ocr-regions",
        choices=("all", "header-footer"),
        default="all",
        help="Giới hạn vùng tìm/xóa; OCR nội dung và kiểm tra cuối vẫn toàn trang",
    )
    parser.add_argument(
        "--margin-fraction",
        type=float,
        default=0.15,
        help="Tỷ lệ chiều cao mỗi vùng header/footer, mặc định 0.15",
    )
    parser.add_argument(
        "--expected-watermarks",
        type=int,
        nargs=3,
        default=None,
        metavar=("HEADER", "FOOTER", "BODY"),
        help="Số watermark từng vùng mỗi trang (VD: 2 2 1); lệch sẽ xuất review",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Phân loại PDF, không ghi kết quả"
    )
    parser.add_argument(
        "--ocr-device",
        choices=("auto", "gpu", "cpu"),
        default="auto",
        help="Thiết bị OCR: auto (ưu tiên GPU: CMP 30HX/DirectML/CUDA), gpu hoặc cpu",
    )
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return 0

    try:
        config = Config(
            tessdata=args.tessdata,
            ocr_language=args.ocr_language,
            ocr_dpi=args.ocr_dpi,
            ocr_regions=args.ocr_regions,
            margin_fraction=args.margin_fraction,
            expected_watermarks=args.expected_watermarks,
            dry_run=args.dry_run,
            workers=args.workers,
            use_cache=not args.no_cache,
            ocr_device=args.ocr_device,
        )
    except ValueError as exc:
        parser.error(str(exc))
    folder = Path(__file__).resolve().parent
    files = (
        [path.resolve() for path in args.files] if args.files else discover_pdfs(folder)
    )
    print("=" * 48)
    print(" AUTO PDF UNLOCKER V2 + WATERMARK CLEANER")
    print("=" * 48)
    print(f"\nWorking directory:\n{folder}\n")
    print(f"Found {len(files)} PDF files.\n")

    totals = {
        "success": 0,
        "skipped": 0,
        "failed": 0,
        "review": 0,
        "removed": 0,
        "restrictions": 0,
        "ocr_pages": 0,
        "remaining": 0,
        "cached_pages": 0,
    }
    fresh_seconds = 0.0
    for index, path in enumerate(files, 1):
        print(f"[{index}/{len(files)}] {path.name}\n")
        started = time.perf_counter()
        result = process_pdf(path, config)
        elapsed = time.perf_counter() - started
        if not result.cached_pages:
            fresh_seconds += elapsed
        totals[result.status] += 1
        totals["removed"] += result.watermarks_removed
        totals["restrictions"] += result.restrictions_fixed
        totals["ocr_pages"] += result.ocr_pages
        totals["remaining"] += result.watermarks_remaining
        totals["cached_pages"] += result.cached_pages
        print(
            f"  [TIME] {elapsed:.2f}s; OCR mới: {result.ocr_pages}; cache: {result.cached_pages}"
        )
        print(f"\n  {result.status.upper()}\n")

    print("=" * 48)
    print(" SUMMARY")
    print("=" * 48)
    print(f"\nPDF files found       : {len(files)}")
    print(f"Successfully processed: {totals['success']}")
    print(f"Skipped               : {totals['skipped']}")
    print(f"Failed                : {totals['failed']}")
    print(f"Needs review          : {totals['review']}")
    print(f"OCR pages             : {totals['ocr_pages']}")
    print(f"Cached pages          : {totals['cached_pages']}")
    if totals["ocr_pages"]:
        print(
            f"Fresh OCR pages/sec   : {totals['ocr_pages'] / max(fresh_seconds, 0.0001):.3f}"
        )
    print(f"Watermarks unresolved : {totals['remaining']}")
    print(f"Watermarks removed    : {totals['removed']}")
    print(f"PDF restrictions fixed: {totals['restrictions']}\n")
    print("=" * 48)
    return 1 if totals["failed"] else 2 if totals["review"] else 0


if __name__ == "__main__":
    sys.exit(main())
