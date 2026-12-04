"""
MammoScan AI — Secure File Validation & Private Storage Helpers
"""

import io
import uuid
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError


ALLOWED_EXT = {"jpg", "jpeg", "png"}


def validate_upload_file(file_storage, max_bytes: int) -> tuple[bool, str | None, str | None]:
    """
    Validate an uploaded FileStorage object:
    - non-empty filename and allowed extension
    - file size within max_bytes
    - valid image header & decodable pixel data via Pillow
    Returns (is_valid, ext, error_message)
    """
    if not file_storage or not file_storage.filename:
        return False, None, "No file selected."

    filename = file_storage.filename.strip()
    if "." not in filename:
        return False, None, "File has no extension. Upload a JPG, JPEG, or PNG."

    ext = filename.rsplit(".", 1)[1].lower()
    if ext not in ALLOWED_EXT:
        return False, None, f"Unsupported file type '.{ext}'. Only JPG, JPEG, and PNG are allowed."

    stream = file_storage.stream
    stream.seek(0, 2)
    size = stream.tell()
    stream.seek(0)
    if size <= 0:
        return False, None, "Uploaded file is empty."
    if size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        mb_label = f"{int(max_mb)}" if max_bytes % (1024 * 1024) == 0 else f"{max_mb:.1f}"
        return False, None, f"File exceeds maximum allowed size ({mb_label} MB)."

    try:
        img = Image.open(stream)
        img.verify()
        stream.seek(0)
        # Second pass decode check
        img2 = Image.open(stream)
        img2.load()
        stream.seek(0)
    except (UnidentifiedImageError, OSError, Exception):
        stream.seek(0)
        return False, None, "Invalid or corrupted image file. Please upload a valid JPG or PNG."

    return True, ext, None


def save_uploaded_scan_securely(file_storage, ext: str, scans_dir: Path) -> str:
    """
    Save uploaded image with a randomized UUID filename inside private storage.
    Never includes patient names, IDs, or original filenames on disk.
    Returns the randomized filename.
    """
    scans_dir.mkdir(parents=True, exist_ok=True)
    rand_name = f"scan_{uuid.uuid4().hex}.{ext}"
    dest = (scans_dir / rand_name).resolve()
    if dest.parent != scans_dir.resolve():
        raise ValueError("Invalid destination path.")
    file_storage.stream.seek(0)
    file_storage.save(str(dest))
    return rand_name


def save_array_png_securely(arr: np.ndarray, dest_dir: Path, prefix: str, is_gray: bool = False) -> str | None:
    """Save a numpy array (uint8) as a randomized PNG inside private storage."""
    if arr is None:
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    rand_name = f"{prefix}_{uuid.uuid4().hex}.png"
    dest = (dest_dir / rand_name).resolve()
    if dest.parent != dest_dir.resolve():
        raise ValueError("Invalid destination path.")
    mode = "L" if is_gray else "RGB"
    Image.fromarray(arr.astype(np.uint8), mode=mode).save(str(dest), format="PNG")
    return rand_name


def safe_resolve_private_file(base_dir: Path, filename: str | None) -> Path | None:
    """Safely resolve a stored filename inside base_dir, preventing path traversal."""
    if not filename:
        return None
    candidate = (base_dir / Path(filename).name).resolve()
    if candidate.parent != base_dir.resolve():
        return None
    if not candidate.exists() or not candidate.is_file():
        return None
    return candidate


def delete_private_file(base_dir: Path, filename: str | None) -> None:
    """Safely delete a file from private storage if it exists."""
    p = safe_resolve_private_file(base_dir, filename)
    if p is not None:
        try:
            p.unlink()
        except OSError:
            pass


def encode_array_png_bytes(arr: np.ndarray, is_gray: bool = False) -> bytes | None:
    """Encode a uint8 numpy array as in-memory PNG bytes."""
    if arr is None:
        return None
    mode = "L" if is_gray else "RGB"
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def media_content_type(ext_or_name: str | None) -> str:
    """Return an explicit MIME type for private stored scan media."""
    val = (ext_or_name or "").lower().lstrip(".")
    if val.endswith((".jpg", ".jpeg")) or val in {"jpg", "jpeg"}:
        return "image/jpeg"
    return "image/png"
