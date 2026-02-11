import os
from pathlib import Path
import pandas as pd
from PIL import Image
from PIL.ExifTags import TAGS
import warnings
try:
    import rawpy
    RAWPY_AVAILABLE = True
except ImportError:
    RAWPY_AVAILABLE = False

warnings.filterwarnings('ignore')

import time
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor


def _format_bytes(num_bytes: int) -> str:
    num_bytes = int(num_bytes or 0)
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for u in units:
        if size < 1024 or u == units[-1]:
            return f"{size:.2f}{u}" if u != "B" else f"{int(size)}{u}"
        size /= 1024.0
    return f"{size:.2f}TB"


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, s = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{s:02d}s"
    hours, m = divmod(minutes, 60)
    return f"{hours}h{m:02d}m"


@dataclass
class ProgressEstimator:
    total_files: int
    total_bytes: int
    start_ts: float = time.perf_counter()
    processed_files: int = 0
    processed_bytes: int = 0

    def advance(self, file_bytes: int) -> None:
        self.processed_files += 1
        self.processed_bytes += int(file_bytes or 0)

    def status_suffix(self) -> str:
        elapsed = time.perf_counter() - self.start_ts

        # Prefer byte-based ETA when we know total_bytes; fallback to file-based.
        eta = None
        if self.total_bytes > 0 and self.processed_bytes > 0:
            rate_bps = self.processed_bytes / max(elapsed, 1e-9)
            remaining = max(self.total_bytes - self.processed_bytes, 0)
            eta = remaining / max(rate_bps, 1e-9)
        elif self.total_files > 0 and self.processed_files > 0:
            rate_fps = self.processed_files / max(elapsed, 1e-9)
            remaining = max(self.total_files - self.processed_files, 0)
            eta = remaining / max(rate_fps, 1e-9)

        pct = (100.0 * self.processed_files / self.total_files) if self.total_files else 0.0
        eta_str = _format_duration(eta) if eta is not None else "?"
        return (
            f" | {self.processed_files}/{self.total_files} ({pct:.1f}%)"
            f" | { _format_bytes(self.processed_bytes) }/{ _format_bytes(self.total_bytes) }"
            f" | elapsed {_format_duration(elapsed)}"
            f" | ETA {eta_str}"
        )


# --- EXIF extraction tuning (faster + smaller output) ---
# Keep this list aligned with what main.py/analysis actually uses.
WANTED_EXIF_FIELDS = {
    # Core camera + capture time
    "Make",
    "Model",
    "DateTime",
    "DateTimeOriginal",
    "DateTimeDigitized",

    # Exposure triangle + related
    "ISOSpeedRatings",
    "ExposureTime",
    "FNumber",
    "ApertureValue",
    "ExposureBiasValue",
    "FocalLength",
    "Flash",

    # Dimensions (often present for rendered formats; may be missing in some RAWs)
    "PixelXDimension",
    "PixelYDimension",
    "ExifImageWidth",
    "ExifImageHeight",
}

# Precompute piexif tag-id -> tag-name for each IFD once (avoids repeated dict lookups).
PIEXIF_TAGNAME_BY_IFD = {}
for _ifd in ("0th", "Exif", "GPS", "1st", "Interop"):
    _m = {}
    try:
        for _tag_id, _info in piexif.TAGS[_ifd].items():
            _name = _info.get("name")
            if isinstance(_name, bytes):
                _name = _name.decode(errors="replace")
            _m[_tag_id] = _name
    except Exception:
        _m = {}
    PIEXIF_TAGNAME_BY_IFD[_ifd] = _m


def extract_exif_from_file(file_path):
    """Extract EXIF data from an image file (.ARW, .DNG, etc.) using rawpy for RAW and Pillow for raster."""
    exif_data = {}
    exif_data["file_path"] = str(file_path)
    exif_data["file_name"] = file_path.name

    # Ensure stable output columns for downstream compatibility
    for k in WANTED_EXIF_FIELDS:
        exif_data.setdefault(k, None)

    suffix = (getattr(file_path, "suffix", "") or "").lower()
    is_raster = suffix in {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".heic", ".heif"}
    is_raw = suffix in {".arw", ".dng", ".nef", ".cr2", ".cr3", ".rw2", ".orf"}

    def _maybe_store(tag_name, value):
        if not tag_name or tag_name not in WANTED_EXIF_FIELDS:
            return
        if value is None:
            return
        try:
            exif_data[tag_name] = str(value)
        except Exception:
            exif_data[tag_name] = "Unable to convert value"

    def _store_exif_datetime(exif_key, epoch_seconds):
        if exif_key not in WANTED_EXIF_FIELDS or not epoch_seconds:
            return
        try:
            dt = time.strftime("%Y:%m:%d %H:%M:%S", time.localtime(int(epoch_seconds)))
            exif_data[exif_key] = dt
        except Exception:
            pass

    # RAW: rawpy only (hard drop of piexif)
    if is_raw:
        if not RAWPY_AVAILABLE:
            exif_data["error"] = "rawpy not installed; cannot read RAW metadata"
            return exif_data
        try:
            with rawpy.imread(str(file_path)) as raw:
                md = raw.metadata

                _maybe_store("Make", getattr(md, "camera_make", None))
                _maybe_store("Model", getattr(md, "camera_model", None))
                _maybe_store("ISOSpeedRatings", getattr(md, "iso_speed", None))
                _maybe_store("ExposureTime", getattr(md, "shutter", None))
                _maybe_store("FNumber", getattr(md, "aperture", None))
                _maybe_store("FocalLength", getattr(md, "focal_len", None))

                ts = getattr(md, "timestamp", None)
                _store_exif_datetime("DateTimeOriginal", ts)
                _store_exif_datetime("DateTimeDigitized", ts)
                _store_exif_datetime("DateTime", ts)

                # Dimensions without decoding the image
                try:
                    w = getattr(raw.sizes, "width", None)
                    h = getattr(raw.sizes, "height", None)
                    _maybe_store("PixelXDimension", w)
                    _maybe_store("PixelYDimension", h)
                    _maybe_store("ExifImageWidth", w)
                    _maybe_store("ExifImageHeight", h)
                except Exception:
                    pass

            return exif_data
        except Exception as e_raw:
            exif_data["error"] = str(e_raw)
            return exif_data

    # Raster: Pillow only
    if is_raster:
        try:
            with Image.open(file_path) as image:
                exif_dict = image.getexif()
                if exif_dict:
                    for tag_id, value in exif_dict.items():
                        tag_name = TAGS.get(tag_id, str(tag_id))
                        _maybe_store(tag_name, value)
                else:
                    exif_data["error"] = "No EXIF data found"
            return exif_data
        except Exception as e_raster:
            exif_data["error"] = str(e_raster)
            return exif_data

    # Everything else: unsupported without piexif
    exif_data["error"] = f"Unsupported file type for metadata extraction: {suffix or '<no extension>'}"
    return exif_data


def crawl_and_extract_exif(
    root_path,
    output_csv=None,
    max_workers=None,
    progress_every=200,
    hdd_mode=True,
):
    """
    Crawl all folders in root_path and extract EXIF data from .ARW and .DNG files

    HDD tuning:
      - keep worker count low
      - keep processing order stable
      - avoid queueing all tasks at once
    """
    root_path = Path(root_path)

    if not root_path.exists():
        raise ValueError(f"Path does not exist: {root_path}")

    image_files = list(root_path.rglob('*.ARW')) + list(root_path.rglob('*.DNG'))
    print(f"Found {len(image_files)} image files in {root_path}.")

    if not image_files:
        print(f"No .ARW or .DNG files found in {root_path}")
        return pd.DataFrame()

    # --- added: sort to improve locality (reduces seek thrash on HDDs) ---
    # Path sorting tends to group files in the same folders together.
    image_files.sort(key=lambda p: str(p))

    # --- existing code: compute total size up-front ---
    sizes = []
    total_bytes = 0
    for p in image_files:
        try:
            b = p.stat().st_size
        except OSError:
            b = 0
        sizes.append(b)
        total_bytes += b

    est = ProgressEstimator(total_files=len(image_files), total_bytes=total_bytes)

    print(
        f"Found {len(image_files)} image files. Total size: {_format_bytes(total_bytes)}. "
        f"Extracting EXIF data..."
        f"{est.status_suffix()}"
    )

    # --- changed: HDD-friendly default worker count ---
    if max_workers is None:
        if hdd_mode:
            # HDD + large RAWs: keep this low to avoid seek thrash.
            max_workers = 2
        else:
            cpu = os.cpu_count() or 4
            max_workers = min(32, cpu + 4)

    exif_list = []

    def _task(idx_and_path):
        idx, file_path = idx_and_path
        return idx, file_path, extract_exif_from_file(file_path)

    # --- changed: use executor.map (streaming) instead of submitting everything + as_completed ---
    # This limits the amount of in-flight work and tends to behave better on HDDs.
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for completed, (idx, file_path, exif_dict) in enumerate(
            pool.map(_task, enumerate(image_files), chunksize=1),
            start=1,
        ):
            exif_list.append(exif_dict)
            est.advance(sizes[idx])

            if completed == 1 or (progress_every and completed % progress_every == 0):
                print(f"Processing [{completed}/{len(image_files)}]: {file_path.name}{est.status_suffix()}")

    # Create DataFrame
    df = pd.DataFrame(exif_list)

    cols = ['file_path', 'file_name'] + [col for col in df.columns if col not in ['file_path', 'file_name']]
    df = df[cols]

    if output_csv is None:
        output_csv = root_path / 'exif_data.csv'

    output_path = Path(output_csv)
    df.to_csv(output_path, index=False, encoding='utf-8')

    print(f"\nExported {len(df)} files to: {output_path}{est.status_suffix()}")
    print(f"Total EXIF columns: {len(df.columns)}{est.status_suffix()}")

    return df


if __name__ == "__main__":
    ROOT_PATH = r"D:\Photos"
    OUTPUT_CSV = None

    # HDD-friendly defaults: hdd_mode=True and low worker count.
    df = crawl_and_extract_exif(ROOT_PATH, OUTPUT_CSV, max_workers=None, progress_every=25, hdd_mode=True)
    print("\nFirst few rows of the dataframe:")
    print(df.head())
