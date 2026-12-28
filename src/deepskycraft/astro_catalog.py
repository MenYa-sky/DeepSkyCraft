"""Image astrometry and stellar depth estimates from Gaia DR3 parallaxes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
import hashlib
from io import BytesIO
import json
import logging
import math
from numbers import Integral
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event, Thread
from time import monotonic, time
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from xml.parsers.expat import ExpatError

import numpy as np

from ._env import setting

if TYPE_CHECKING:
    from astropy.io import fits
    from astropy.wcs import WCS

ESTIMATED_DEPTH_SOURCE = 0
GAIA_DR3_DEPTH_SOURCE = 1
HIPPARCOS_DEPTH_SOURCE = 2
ESTIMATED_DEPTH_CONFIDENCE = 0.25
_ASTAP_LOCATIONS = (r"H:\astap\astap.exe", r"C:\Program Files\astap\astap.exe", r"C:\astap\astap.exe")
_PROJECT_ASTAP = Path(__file__).resolve().parents[2] / "tools" / "astap"
_ASTAP_RASTER = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_ASTAP_FITS = {".fits", ".fit", ".fts"}
_ASTAP_TIMEOUT_TTL_SEC = 5 * 60
_DEFAULT_ROW_LIMIT = 8000
_DEFAULT_MAX_G_MAG = 16.5
_GAIA_TAP_ENDPOINTS = (
    "https://gea.esac.esa.int/tap-server/tap",
    "https://gaia.aip.de/tap",
    "https://dc.g-vo.org/tap",
)
_GAIA_TAP_TIMEOUT_SEC = 8.0
_HARVARD = "vizier.cfa.harvard.edu"
_GAIA_VIZIER_TIMEOUT = 20
_HIP_TIMEOUT = 8
_GAIA_COLUMNS = ("source_id", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag")
_LOG = logging.getLogger(__name__)


# Approximate J2000 field centers, in degrees. Extended objects have no unique center.
_TARGET_FIELDS = (
    (266.405, -28.936, "银心|银河中心|Galactic Center"),
    (246.3, -24.5, "天蝎座|Scorpius|蛇夫座ρ|Rho Ophiuchi|ρ Ophiuchi"),
    (85.25, -2.46, "巴环|巴纳德环|Barnard's Loop|Barnard Loop"),
    (83.63, 22.01, "M1|Crab|Crab Nebula|蟹状星云"),
    (270.92, -24.38, "M8|Lagoon Nebula|礁湖星云"),
    (250.42, 36.46, "M13|Hercules Cluster|武仙座球状星团"),
    (274.70, -13.81, "M16|Eagle Nebula|鹰状星云"),
    (275.20, -16.17, "M17|Omega Nebula|Swan Nebula|天鹅星云"),
    (270.60, -23.03, "M20|Trifid Nebula|三叶星云"),
    (10.68, 41.27, "M31|Andromeda|Andromeda Galaxy|仙女座星系"),
    (23.46, 30.66, "M33|Triangulum Galaxy|三角座星系"),
    (83.82, -5.39, "M42|Orion|Orion Nebula|猎户座|猎户座大星云|猎户座星云"),
    (56.75, 24.12, "M45|Pleiades|Seven Sisters|昴星团"),
    (202.47, 47.20, "M51|Whirlpool Galaxy|涡状星系"),
    (148.89, 69.07, "M81|Bode's Galaxy|波德星系"),
    (148.97, 69.68, "M82|Cigar Galaxy|雪茄星系"),
    (168.70, 55.02, "M97|Owl Nebula|猫头鹰星云"),
    (210.80, 54.35, "M101|Pinwheel Galaxy|风车星系"),
    (189.998, -11.62, "M104|Sombrero Galaxy|草帽星系"),
    (315.0, 44.59, "NGC7000|North America Nebula|北美洲|北美星云|北美洲星云"),
    (313.0, 31.72, "NGC6992|Eastern Veil|Veil Nebula|面纱|面纱星云|东面纱"),
    (311.42, 30.72, "NGC6960|Western Veil|西面纱"),
    (303.03, 38.35, "NGC6888|Crescent Nebula|眉月星云"),
    (60.21, 36.42, "NGC1499|California Nebula|加州星云"),
    (13.21, 56.62, "NGC281|Pacman Nebula|吃豆人星云"),
    (315.40, 68.16, "NGC7023|Iris Nebula|鸢尾花星云"),
    (341.83, 58.12, "NGC7380|Wizard Nebula|巫师星云"),
    (85.25, -2.46, "IC434|Horsehead|Horsehead Nebula|马头|马头星云"),
    (324.75, 57.5, "IC1396|Elephant Trunk|象鼻星云"),
    (38.3, 61.47, "IC1805|Heart Nebula|心脏星云"),
    (42.1, 60.43, "IC1848|Soul Nebula|灵魂星云"),
    (80.7, 33.42, "IC410|Tadpole Nebula|蝌蚪星云"),
    (333.73, 73.42, "LDN1235|Dark Shark|Shark Nebula|鲨鱼星云"),
)
_TARGET_NAMES = {name.casefold().replace(" ", ""): (ra, dec)
                 for ra, dec, aliases in _TARGET_FIELDS for name in aliases.split("|")}
_SEXAGESIMAL = re.compile(
    r"(\d{1,2})[:h](\d{1,2})[:m](\d+(?:\.\d+)?)s?[\s,]+"
    r"([+-]?)(\d{1,2})[:d](\d{1,2})[:m](\d+(?:\.\d+)?)s?", re.I,
)


def resolve_target_hint(hint: str) -> tuple[float, float] | None:
    hint = hint.strip().replace("，", ",").replace("−", "-")
    for alias in hint.split("/"):
        if center := _TARGET_NAMES.get("".join(alias.casefold().split())):
            return center
    if match := _SEXAGESIMAL.fullmatch(hint):
        h, m, s, sign, d, arcmin, arcsec = match.groups()
        if max(float(v) for v in (m, s, arcmin, arcsec)) >= 60:
            return None
        ra = 15 * (int(h) + int(m) / 60 + float(s) / 3600)
        dec = (int(d) + int(arcmin) / 60 + float(arcsec) / 3600) * (-1 if sign == "-" else 1)
    else:
        try:
            ra, dec = map(float, re.split(r"(?:\s*,\s*|\s+)", hint))
        except ValueError:
            return None
    return (ra, dec) if 0 <= ra < 360 and -90 <= dec <= 90 else None


def photo_target_hint(stem: str) -> tuple[float, float] | None:
    """Also recognise camera/export suffixes such as M31-20241228_Master."""
    label = re.sub(r"^\d{8}[-_ ]+", "", stem)
    prefix = re.match(r"^((?:M|NGC|IC|LDN)\s*\d+|银心|银河中心|Galactic Center|天蝎座|Scorpius|"
                      r"蛇夫座ρ|Rho Ophiuchi|ρ Ophiuchi|巴环|巴纳德环|Barnard'?s? Loop)[_ &、-]", label, re.I)
    return resolve_target_hint(stem) or _TARGET_NAMES.get("".join(label.casefold().split())) or (
        resolve_target_hint(prefix[1]) if prefix else None)


def _wide_photo_fov(path: Path) -> float | None:
    """Estimate vertical field from 35 mm equivalent focal length and image aspect."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            focal = float(image.getexif().get_ifd(34665).get(41989, 0))
            width, height = image.size
    except (OSError, ValueError, TypeError, SyntaxError, ZeroDivisionError):
        return None
    if not 0 < focal < 250:
        return None
    sensor_height = math.hypot(36, 24) * height / math.hypot(width, height)
    fov = math.degrees(2 * math.atan(sensor_height / (2 * focal)))
    return round(fov, 3) if 6 <= fov <= 80 else None


@dataclass(frozen=True)
class GaiaCone:
    """Gaia DR3 cone in ICRS, in degrees."""

    ra_deg: float
    dec_deg: float
    radius_deg: float


@dataclass(frozen=True)
class GaiaSource:
    source_id: int
    ra_deg: float
    dec_deg: float
    parallax_mas: float | None
    parallax_error_mas: float | None
    g_mag: float | None
    bp_rp: float | None = None
    catalog: str = "gaia_dr3"
    pmra: float | None = None
    pmdec: float | None = None


@dataclass(frozen=True)
class GaiaCatalogCache:
    """Local cache for Gaia DR3 cone queries, including empty results."""

    root: Path = Path(".cache/gaia")

    def _entry(self, cone: GaiaCone) -> Path:
        key = json.dumps(asdict(cone), sort_keys=True, allow_nan=False).encode("ascii")
        return self.root / f"{hashlib.sha256(key).hexdigest()}.json"

    def load(self, cone: GaiaCone) -> tuple[GaiaSource, ...] | None:
        try:
            rows = json.loads(self._entry(cone).read_bytes())
            if not isinstance(rows, list):
                raise ValueError("Expected a list of catalog rows")
            sources = tuple(GaiaSource(**row) for row in rows)
            if any(not (isinstance(row.source_id, int) and 0 <= row.ra_deg < 360
                        and -90 <= row.dec_deg <= 90) for row in sources):
                raise ValueError("Invalid catalog identifier or coordinates")
            return sources
        except FileNotFoundError:
            return None
        except (OSError, TypeError, ValueError) as exc:
            # A broken cone must not prevent trying another cache or catalog.
            _LOG.warning("Ignoring unreadable catalog cache (%s)", type(exc).__name__)
            return None

    def store(self, cone: GaiaCone, sources: tuple[GaiaSource, ...]) -> None:
        entry = self._entry(cone)
        payload = json.dumps([asdict(source) for source in sources], allow_nan=False).encode("utf-8")
        self.write_entry(entry, payload)

    @staticmethod
    def write_entry(entry: Path, payload: bytes) -> None:
        """Atomically publish a validated catalog response."""
        entry.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=entry.parent, delete=False) as temporary:
            pending = Path(temporary.name)
            try:
                temporary.write(payload)
                temporary.close()
                pending.replace(entry)
            finally:
                pending.unlink(missing_ok=True)


@dataclass(frozen=True)
class HipparcosCatalogCache(GaiaCatalogCache):
    """JSON cone cache for the new Hipparcos reduction."""

    root: Path = Path(".cache/hipparcos")


@dataclass(frozen=True)
class WcsSolveResult:
    wcs: WCS
    solver: str
    ra_center_deg: float
    dec_center_deg: float
    fov_radius_deg: float
    pixel_scale_arcsec: float


def find_astap_executable(explicit_path: str | Path | None = None) -> Path | None:
    candidates = (
        explicit_path,
        *(directory / name for directory in _local_astap_dirs() for name in ("astap_cli.exe", "astap.exe")),
        setting("ASTAP_EXE"),
    )
    for candidate in candidates:
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser().resolve()
    for name in ("astap_cli", "astap"):
        if found := shutil.which(name):
            return Path(found).resolve()
    for location in _ASTAP_LOCATIONS:
        if Path(location).is_file():
            return Path(location)
    return None


def _local_astap_dirs() -> tuple[Path, ...]:
    return (_PROJECT_ASTAP, Path.cwd() / "tools" / "astap")


def find_astap_database_dir(astap_exe: Path | None = None) -> Path | None:
    """Locate D80 tiles in the project or alongside the selected executable."""
    candidates = [path for directory in _local_astap_dirs() for path in (directory / "D80", directory)]
    if astap_exe is not None:
        candidates.append(Path(astap_exe).expanduser().resolve().parent / "D80")
    for directory in candidates:
        if directory.is_dir() and any(directory.glob("d80_*.1476")):
            return directory.resolve()
    return None


def _wcs_result(header: fits.Header, solver: str) -> WcsSolveResult | None:
    from astropy.wcs import WCS, WcsError
    from astropy.wcs.utils import proj_plane_pixel_scales

    try:
        width, height = header.get("NAXIS1", 0), header.get("NAXIS2", 0)
        if width <= 0 or height <= 0:
            return None
        wcs = WCS(header).celestial
        if not wcs.has_celestial:
            return None
        x, y = (width - 1) / 2, (height - 1) / 2
        center = wcs.pixel_to_world(x, y).icrs
        corners = wcs.pixel_to_world(
            [-0.5, width - 0.5, -0.5, width - 0.5],
            [-0.5, -0.5, height - 0.5, height - 0.5],
        ).icrs
        radius = float(center.separation(corners).deg.max())
        scale = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.0
    except (TypeError, ValueError, WcsError):
        return None
    if not (math.isfinite(radius) and math.isfinite(scale) and radius > 0 and scale > 0):
        return None
    wcs.pixel_shape = (width, height)
    return WcsSolveResult(wcs, solver, float(center.ra.deg), float(center.dec.deg), radius, scale)


def _astap_header(path: Path) -> fits.Header | None:
    from astropy.io import fits

    try:
        # ASTAP can use the Windows code page for descriptive FITS cards.
        # WCS keywords and numeric values are ASCII.
        raw = path.read_bytes().decode("ascii", errors="replace").replace("\ufffd", "?")
        # Older ASTAP builds can write newline-delimited cards.
        separator = "\n" if "\n" in raw else ""
        return fits.Header.fromstring(raw, sep=separator)
    except (OSError, ValueError):
        return None


def check_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("已取消构建")


def _scale_wcs(wcs: WCS, source_size: tuple[int, int], working_size: tuple[int, int]) -> WCS:
    """Move a WCS between grids resized about their pixel edges."""
    if source_size == working_size:
        return wcs
    if wcs.has_distortion:
        raise ValueError("resizing a WCS with pixel distortion is unsupported")
    scale = np.asarray(working_size, dtype=np.float64) / source_size
    scaled = wcs.deepcopy()
    scaled.wcs.crpix = (wcs.wcs.crpix - 0.5) * scale + 0.5
    if wcs.wcs.has_cd():
        scaled.wcs.cd = wcs.wcs.cd / scale
    else:
        scaled.wcs.pc = wcs.wcs.get_pc() / scale
    scaled.pixel_shape = working_size
    return scaled


def _write_astap_input(
    image_path: Path, directory: Path, is_fits: bool,
) -> tuple[Path, tuple[int, int]]:
    from astropy.io import fits
    from PIL import Image
    import cv2

    suffix = image_path.suffix.lower()
    if suffix in _ASTAP_RASTER or suffix in _ASTAP_FITS:
        if suffix in _ASTAP_FITS:
            with fits.open(image_path) as hdus:
                header = next((h.header for h in hdus if h.is_image and h.header["NAXIS"] >= 2), None)
                if header is None:
                    raise ValueError("No FITS image for ASTAP")
                size = (header["NAXIS1"], header["NAXIS2"])
        else:
            with Image.open(image_path) as image:
                size = image.size
        # A private copy also isolates the source from any solver-side writes.
        input_path = directory / ("image" + suffix)
        shutil.copy2(image_path, input_path)
        return input_path, size

    input_path = directory / "image.fits"
    if is_fits:
        mono = np.asarray(fits.getdata(image_path))
        if mono.ndim == 3 and mono.shape[0] in (1, 3):
            mono = mono.mean(axis=0)
        if mono.ndim != 2:
            raise ValueError("ASTAP requires a two-dimensional image")
    else:
        mono = cv2.imdecode(
            np.fromfile(image_path, dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if mono is None:
            raise ValueError("Could not decode image for ASTAP")
    if mono.dtype == np.uint8:
        mono = mono.astype(np.uint16) * 257
    elif mono.dtype.kind != "u" or mono.dtype.itemsize != 2:
        data = mono.astype(np.float64)
        finite = np.isfinite(data)
        low, high = data[finite].min(), data[finite].max()
        if high <= low:
            raise ValueError("ASTAP requires a nonconstant image")
        normalized = np.where(finite, (data - low) / (high - low), 0.0)
        mono = np.rint(normalized * 65535.0).astype(np.uint16)
    fits.PrimaryHDU(mono).writeto(input_path)
    return input_path, mono.shape[::-1]


def _recenter_patch(header: fits.Header, origin: tuple[int, int], side: int, size: tuple[int, int]):
    """Refit a local TAN plate around the optical center of the full raster."""
    from astropy.wcs import WCS

    header = header.copy()
    header["NAXIS"] = 2
    header["NAXIS1"] = header["NAXIS2"] = side
    local = WCS(header).celestial
    if not local.has_celestial:
        return None
    center = (np.asarray(size)-1) / 2 - origin
    sky = local.pixel_to_world(*center).icrs
    tangent = WCS(naxis=2)
    tangent.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    tangent.wcs.crval = [sky.ra.deg, sky.dec.deg]
    tangent.wcs.crpix = [1., 1.]
    # The offset patch has a different tangent point. Merely adding its pixel
    # offset to CRPIX would introduce perspective errors on the far side.
    points = np.linspace(0, side-1, 5)
    x, y = (axis.ravel() for axis in np.meshgrid(points, points))
    plane = np.column_stack(tangent.world_to_pixel(local.pixel_to_world(x, y)))
    design = np.column_stack((x-center[0], y-center[1], np.ones_like(x)))
    fit, _, rank, _ = np.linalg.lstsq(design, plane, rcond=None)
    if rank < 3 or not np.isfinite(fit).all() or np.linalg.cond(fit[:2]) > 1.1:
        return None
    tangent.wcs.cd = fit[:2].T
    tangent.wcs.crpix = center + origin + 1 - np.linalg.solve(fit[:2].T, fit[2])
    tangent.wcs.set()
    result = tangent.to_header()
    result["NAXIS"] = 2
    result["NAXIS1"], result["NAXIS2"] = size
    return result


def _solve_wide_patch(command: list[str], source: Path, fov: float, database: Path,
                      deadline: float, cancel_event: Event | None) -> bool:
    """Try off-center star fields when nebulosity obscures the central pattern."""
    from astropy.io import fits
    import cv2

    image = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        return False
    h, w = image.shape
    half = int(.35 * min(w, h)) // 2
    if half < 256:
        return False
    angle = math.degrees(2 * math.atan(2*half/h * math.tan(math.radians(fov/2))))
    for i, (fx, fy) in enumerate(((.5, .74), (.5, .26), (.26, .5), (.74, .5))):
        check_cancelled(cancel_event)
        if deadline-monotonic() < .5:
            break
        x, y = round(w*fx)-half, round(h*fy)-half
        patch = source.with_name(f"patch{i}.fits")
        fits.PrimaryHDU(image[y:y+2*half, x:x+2*half].astype(np.uint16)*257).writeto(patch)
        args = command.copy()
        args[args.index("-f")+1] = patch.name
        args[args.index("-fov")+1] = str(round(angle, 3))
        args[args.index("-r")+1] = str(round(15 + .3*fov))
        if "-d" in args:
            args[args.index("-d")+1] = str(database)
        else:
            args.extend(("-d", str(database)))
        args.extend(("-z", "1", "-s", "1500", "-t", "0.015"))
        try:
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            code, _ = _run_astap(args, patch.parent, min(remaining, 2.5), cancel_event)
            if code or (header := _astap_header(patch.with_suffix(".wcs"))) is None:
                continue
            plate = _recenter_patch(header, (x, y), 2*half, (w, h))
            if plate is None or (solution := _wcs_result(plate, "astap")) is None:
                continue
            expected_scale = 2*math.degrees(math.tan(math.radians(fov / 2)))*3600 / h
            if not .8 < solution.pixel_scale_arcsec / expected_scale < 1.2:
                continue
            plate.tofile(source.with_name("recentered.wcs"))
            return True
        except (ValueError, np.linalg.LinAlgError, subprocess.TimeoutExpired):
            continue
    return False


def _astap_solve_attempts(
    command: list[str], input_path: Path, deadline: float, cancel_event: Event | None,
    *, large_hinted: bool = False, wide_fov: float | None = None,
    wide_database: Path | None = None,
) -> str | None:
    """Return a cacheable failure reason, or raise on an operational failure."""
    solved = input_path.with_suffix(".wcs")
    status = input_path.with_suffix(".ini")
    attempts = ["0", "3", "2"] if large_hinted else ["0", "2"]
    if wide_fov is not None:
        if wide_database and large_hinted and wide_fov >= 10:
            attempts.insert(0, "patch")
        attempts.insert(0, "metadata")
    for binning in attempts:
        check_cancelled(cancel_event)
        remaining = deadline - monotonic()
        if binning == "patch":
            import cv2

            try:
                if remaining > 3 and _solve_wide_patch(command, input_path, wide_fov, wide_database,
                                                        min(deadline-2., monotonic()+6.), cancel_event):
                    return None
            except (OSError, ValueError, cv2.error) as exc:
                _LOG.warning("Optional ASTAP patch unavailable (%s), using full frame", type(exc).__name__)
            continue
        if binning != "0" and remaining < 2.0:
            break
        if remaining <= 0:
            return "timeout"
        try:
            args = [*command, "-z", binning]
            if binning == "metadata":
                # Camera metadata may be stale after cropping. Limit the first
                # attempt and leave the original search untouched on failure.
                args[args.index("-fov") + 1] = str(wide_fov)
                # The narrower telephoto fields benefit from binning faint stars.
                args[-1] = "2" if wide_fov < 10 else "1"
                args.extend(("-s", "500" if wide_fov < 10 else "1000", "-t", "0.012"))
                remaining = min(remaining, 6.0)
            elif binning == "3":
                # A smaller search near the supplied target leaves time for
                # a denser star list and a looser pattern tolerance.
                args[args.index("-r") + 1] = "3"
                args.extend(("-s", "500", "-t", "0.015"))
            code, output = _run_astap(args, input_path.parent, remaining, cancel_event)
        except subprocess.TimeoutExpired:
            if binning != "metadata":
                return "timeout"
            solved.unlink(missing_ok=True)
            status.unlink(missing_ok=True)
            continue
        if code == 0 and solved.is_file():
            return None
        if status.is_file():
            output += b"\n" + status.read_bytes()
        if binning != "metadata" and not re.search(rb"\bno (?:plate )?solution found\b", output, re.I):
            raise ValueError("ASTAP failed without a solver result")
        solved.unlink(missing_ok=True)
        status.unlink(missing_ok=True)
    return "no_solution"


def _run_astap(command: list[str], cwd: Path, timeout: float, cancel_event: Event | None) -> tuple[int, bytes]:
    check_cancelled(cancel_event)
    with subprocess.Popen(
        command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        deadline = monotonic() + timeout
        try:
            while True:
                check_cancelled(cancel_event)
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    output, _ = process.communicate(timeout=min(0.1, remaining) if cancel_event else remaining)
                    check_cancelled(cancel_event)
                    return process.returncode, output
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()


def _cached_astap_failure(marker: Path) -> bool:
    """A busy machine can time out on a solvable image. Retry after a short cooldown."""
    try:
        data = json.loads(marker.read_text(encoding="ascii"))
        if not isinstance(data, dict) or data.get("version") != 2:
            return False
        if data.get("reason") == "timeout":
            return 0 <= time() - marker.stat().st_mtime < _ASTAP_TIMEOUT_TTL_SEC
        return data.get("reason") == "no_solution"
    except (OSError, ValueError):
        return False


def solve_image_wcs(
    image_path: str | Path,
    *,
    astap_exe: str | Path | None = None,
    cache_dir: str | Path = Path(".cache/astap"),
    read_cache_dirs: tuple[Path, ...] = (),
    fov_hint_deg: float = 0.0,
    ra_hint_deg: float | None = None,
    dec_hint_deg: float | None = None,
    timeout_sec: float | None = None,
    cancel_event: Event | None = None,
    hint_is_manual: bool = False,
) -> WcsSolveResult | None:
    """Resolve WCS offline. Read older cache directories before the write cache."""
    from astropy.io import fits
    import cv2

    check_cancelled(cancel_event)
    started = monotonic()
    path = Path(image_path)
    is_fits = any(suffix.lower() in (*_ASTAP_FITS, ".fz") for suffix in path.suffixes)
    if is_fits:
        try:
            with fits.open(path) as hdus:
                for hdu in hdus:
                    if hdu.is_image and (result := _wcs_result(hdu.header, "fits_header")):
                        return result
        except (OSError, ValueError):
            return None

    try:
        with path.open("rb") as image:
            digest = hashlib.file_digest(image, "sha256").hexdigest()
            size_bytes = os.fstat(image.fileno()).st_size
    except OSError:
        return None
    directory = Path(cache_dir).resolve()
    hinted = ra_hint_deg is not None and dec_hint_deg is not None
    timeout = timeout_sec if timeout_sec is not None else (18.0 if hinted else 20.0)
    wide_database = None
    if hinted and not is_fits and not fov_hint_deg and path.suffix.lower() in _ASTAP_RASTER:
        wide_database = next((folder / "G05" for folder in _local_astap_dirs()
                              if any((folder / "G05").glob("g05_*.290"))), None)
    version = (6 if wide_database else 5) if hinted else 2
    hint_key = json.dumps([version, ra_hint_deg, dec_hint_deg, fov_hint_deg, timeout, hint_is_manual]).encode("ascii")
    hint_digest = hashlib.sha256(hint_key).hexdigest()[:16]
    failed_name = f"{digest}-{size_bytes}-{hint_digest}.wcs.failed"
    name = f"{digest}-{size_bytes}.wcs"
    entry = directory / name
    for cached_dir in (*read_cache_dirs, directory):
        if (header := _astap_header(cached_dir / name)) is not None:
            if result := _wcs_result(header, "astap"):
                return result
    if any(_cached_astap_failure(base / failed_name) for base in (*read_cache_dirs, directory)):
        return None
    executable = find_astap_executable(astap_exe)
    if executable is None:
        return None

    try:
        directory.mkdir(parents=True, exist_ok=True)
        deadline = started + timeout
        with TemporaryDirectory(dir=directory) as temporary:
            input_path, size = _write_astap_input(path, Path(temporary), is_fits)
            # A relative input name also works with ASTAP builds that use ANSI
            # command-line arguments, even when the cache path contains Unicode.
            command = [str(executable), "-f", input_path.name, "-r", "15" if hinted else "180",
                       "-fov", str(fov_hint_deg), "-wcs"]
            if ra_hint_deg is not None:
                command.extend(("-ra", str(ra_hint_deg / 15.0)))
            if dec_hint_deg is not None:
                command.extend(("-spd", str(dec_hint_deg + 90.0)))
            if database_dir := find_astap_database_dir(executable):
                command.extend(("-d", str(database_dir)))
            wide_fov = _wide_photo_fov(path) if hinted and not fov_hint_deg and not is_fits else None
            failure = _astap_solve_attempts(command, input_path, deadline, cancel_event,
                                            large_hinted=hinted and max(size) >= 3000, wide_fov=wide_fov,
                                            wide_database=wide_database)
            check_cancelled(cancel_event)
            if failure:
                marker = input_path.with_suffix(".failed")
                marker.write_text(json.dumps({"version": 2, "reason": failure}), encoding="ascii")
                marker.replace(directory / failed_name)
                return None
            recentered = input_path.with_name("recentered.wcs")
            solved_path = recentered if recentered.is_file() else input_path.with_suffix(".wcs")
            header = _astap_header(solved_path)
            if header is None:
                return None
            header["NAXIS"] = 2
            header.remove("NAXIS3", ignore_missing=True)
            header["NAXIS1"], header["NAXIS2"] = size
            result = _wcs_result(header, "astap")
            if result is None:
                return None
            if input_path.suffix in _ASTAP_RASTER and solved_path != recentered:
                # ASTAP imports rasters bottom-up. Reflect the FITS (one-based)
                # reference pixel and the Y column of the full linear transform.
                wcs = result.wcs
                wcs.wcs.crpix[1] = size[1] + 1 - wcs.wcs.crpix[1]
                if wcs.wcs.has_cd():
                    wcs.wcs.cd[:, 1] *= -1
                else:
                    wcs.wcs.pc = wcs.wcs.get_pc() * [1, -1]
                header = wcs.to_header()
                header["NAXIS"] = 2
                header["NAXIS1"], header["NAXIS2"] = size
                result = _wcs_result(header, "astap")
                if result is None:
                    return None
            header.tofile(solved_path, overwrite=True)
            solved_path.replace(entry)
            return result
    except (OSError, ValueError, cv2.error, subprocess.SubprocessError):
        return None


def _optional_float(value: object) -> float | None:
    if value is None or np.ma.is_masked(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _catalog_request[T](request: Callable[[], T], timeout: float, cancel_event: Event | None) -> T:
    """Bound the caller's wall time even during DNS or a trickling HTTP response."""
    check_cancelled(cancel_event)
    result = Future()

    def fetch() -> None:
        try:
            result.set_result(request())
        except BaseException as exc:
            result.set_exception(exc)

    worker = Thread(target=fetch, daemon=True, name="catalog-request")
    worker.start()
    deadline = monotonic() + timeout
    while worker.is_alive():
        check_cancelled(cancel_event)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Catalog request deadline exceeded")
        worker.join(min(remaining, 0.1) if cancel_event is not None else remaining)
    check_cancelled(cancel_event)
    return result.result()


def _query_gaia_tap(endpoint: str, cone: GaiaCone, row_limit: int, max_g_mag: float):
    from astropy.io.votable import parse
    from pyvo.dal import TAPResults
    import requests

    ra, dec, radius = map(float, (cone.ra_deg, cone.dec_deg, cone.radius_deg))
    columns = ", ".join((*_GAIA_COLUMNS, "bp_rp", "pmra", "pmdec"))
    brightness = f"phot_g_mean_mag <= {max_g_mag} ORDER BY phot_g_mean_mag ASC, source_id ASC"
    if endpoint == _GAIA_TAP_ENDPOINTS[1]:
        # Constrain the spatial search first so PostgreSQL does not try to
        # scan the all-sky magnitude index to satisfy the ORDER BY.
        language = "PostgreSQL"
        query = f"""
            SELECT {columns} FROM (
                SELECT {columns} FROM gaiadr3.gaia_source
                WHERE pos @ scircle(spoint(radians({ra}), radians({dec})), radians({radius}))
                OFFSET 0
            ) AS region WHERE {brightness} LIMIT {row_limit}
        """
    else:
        language = "ADQL"
        table = "gaiadr3.gaia_source"
        if endpoint == _GAIA_TAP_ENDPOINTS[2]:
            table = "gaia.dr3lite"
            columns = ", ".join((*_GAIA_COLUMNS, "(phot_bp_mean_mag - phot_rp_mean_mag) AS bp_rp", "pmra", "pmdec"))
        query = f"""
            SELECT TOP {row_limit} {columns} FROM {table}
            WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius}))
              AND {brightness}
        """

    # Honor an injected legacy Gaia client. Importing the standard singleton
    # would trigger an extra unbounded ESA status request and print its response.
    legacy_gaia = sys.modules.get("astroquery.gaia")
    if endpoint == _GAIA_TAP_ENDPOINTS[0] and legacy_gaia is not None and not hasattr(legacy_gaia, "GaiaClass"):
        return legacy_gaia.Gaia.launch_job_async(query, dump_to_file=False).get_results()

    with requests.get(
        f"{endpoint}/sync", params={"REQUEST": "doQuery", "LANG": language, "QUERY": query,
                                    "MAXREC": row_limit, "FORMAT": "votable"},
        timeout=(3.0, _GAIA_TAP_TIMEOUT_SEC),
    ) as response:
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise ValueError("Expected a TAP VOTable response")
        return TAPResults(parse(BytesIO(response.content), verify="ignore"), url=endpoint).to_table()


def _query_gaia_vizier(cone: GaiaCone, row_limit: int, max_g_mag: float):
    """Read the same DR3 fields via Harvard's VizieR service, preserving 64-bit IDs."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    names = ("Source", "RA_ICRS", "DE_ICRS", "Plx", "e_Plx", "Gmag", "BP-RP")
    client = Vizier(vizier_server=_HARVARD, columns=[*names, "pmRA", "pmDE", "+Gmag"],
                    column_filters={"Gmag": f"<={max_g_mag}"}, row_limit=row_limit,
                    timeout=_GAIA_VIZIER_TIMEOUT)
    catalog = "I/355/gaiadr3"
    tables = client.query_region(SkyCoord(cone.ra_deg, cone.dec_deg, unit="deg"),
                                 radius=cone.radius_deg * u.deg, catalog=catalog, cache=False)
    if not tables or catalog not in tables.keys():
        raise ValueError("Missing Gaia DR3 VizieR table")
    table = tables[catalog]
    for old, new in zip(names, (*_GAIA_COLUMNS, "bp_rp"), strict=True):
        table.rename_column(old, new)
    for old, new in (("pmRA", "pmra"), ("pmDE", "pmdec")):
        if old in table.colnames:
            table.rename_column(old, new)
    return table


def query_gaia_dr3_cone(
    cone: GaiaCone,
    *,
    cache: GaiaCatalogCache | None = None,
    row_limit: int = _DEFAULT_ROW_LIMIT,
    max_g_mag: float = _DEFAULT_MAX_G_MAG,
    allow_network: bool = True,
    cancel_event: Event | None = None,
) -> tuple[GaiaSource, ...]:
    """Read cached bright Gaia DR3 sources or try TAP and VizieR mirrors."""
    if not isinstance(row_limit, Integral) or row_limit <= 0:
        raise ValueError("row_limit must be a positive integer")
    if not math.isfinite(max_g_mag):
        raise ValueError("max_g_mag must be finite")
    if not (0 <= cone.ra_deg < 360 and -90 <= cone.dec_deg <= 90 and 0 < cone.radius_deg <= 180):
        raise ValueError("Invalid Gaia cone coordinates or radius")

    cache = cache if cache is not None else GaiaCatalogCache()
    if (row_limit, max_g_mag) != (_DEFAULT_ROW_LIMIT, _DEFAULT_MAX_G_MAG):
        # A shallow cone must never satisfy a deeper request for the same sky area.
        cache = GaiaCatalogCache(cache.root / f"top-{row_limit}-g-{float(max_g_mag)}")
    if (sources := cache.load(cone)) is not None:
        return sources
    if not allow_network:
        return ()

    from astroquery.exceptions import RemoteServiceError, TableParseError
    from pyvo.dal import DALAccessError

    override = (setting("GAIA_TAP_URL") or "").strip().rstrip("/")
    esa, aip, gavo = _GAIA_TAP_ENDPOINTS
    endpoints = tuple(dict.fromkeys(filter(None, (override, esa, aip, _HARVARD, gavo))))
    retry_harvard = False
    for attempt, endpoint in enumerate((*endpoints, _HARVARD), 1):
        if attempt > len(endpoints) and not retry_harvard:
            break
        vizier = endpoint == _HARVARD
        query = (partial(_query_gaia_vizier, cone, int(row_limit), float(max_g_mag)) if vizier else
                 partial(_query_gaia_tap, endpoint, cone, int(row_limit), float(max_g_mag)))
        try:
            table = _catalog_request(query, _GAIA_VIZIER_TIMEOUT if vizier else _GAIA_TAP_TIMEOUT_SEC, cancel_event)
            if not set(_GAIA_COLUMNS).issubset(table.colnames):
                raise ValueError("Gaia VOTable is missing required columns")
            sources = tuple(
                GaiaSource(
                    int(row["source_id"]), float(row["ra"]), float(row["dec"]),
                    _optional_float(row["parallax"]), _optional_float(row["parallax_error"]),
                    _optional_float(row["phot_g_mean_mag"]),
                    _optional_float(row["bp_rp"]) if "bp_rp" in table.colnames else None,
                    pmra=_optional_float(row["pmra"]) if "pmra" in table.colnames else None,
                    pmdec=_optional_float(row["pmdec"]) if "pmdec" in table.colnames else None,
                )
                for row in table
            )
        except (OSError, DALAccessError, ExpatError, ValueError, TypeError, OverflowError, KeyError,
                RemoteServiceError, TableParseError) as exc:
            _LOG.debug("Gaia attempt %d at %s failed (%s)", attempt,
                       _HARVARD if vizier else urlsplit(endpoint).hostname, type(exc).__name__)
            # Try another provider before one final retry on transient network errors.
            if vizier and _retryable_catalog_error(exc):
                retry_harvard = True
            continue
        check_cancelled(cancel_event)
        cache.store(cone, sources)
        _LOG.debug("Gaia DR3 returned %d sources from %s", len(sources),
                   _HARVARD if vizier else urlsplit(endpoint).hostname)
        return sources
    raise RuntimeError(f"Gaia DR3 unavailable after {len(endpoints) + int(retry_harvard)} attempts")


def _retryable_catalog_error(exc: Exception) -> bool:
    from requests import ConnectionError, Timeout

    status = getattr(getattr(exc, "response", None), "status_code", None)
    return isinstance(exc, (TimeoutError, Timeout, ConnectionError)) or status in (502, 503, 504)


_TILE_FIELDS = "Source,RA_ICRS,DE_ICRS,Plx,e_Plx,Gmag,BP-RP"
_TILE_LIMIT = 40000
_TILE_TIMEOUT = 60
_FOOTPRINT_TIMEOUT = 105


def _gaia_tiles(solution: WcsSolveResult) -> list[GaiaCone]:
    """Cover the photographic rectangle with at most twelve one-degree cones."""
    wcs = solution.wcs
    if not wcs.pixel_shape or not 1 < solution.fov_radius_deg < 4:
        return []
    w, h = wcs.pixel_shape
    grids = []
    for nx in range(1, 13):
        for ny in range(1, 12 // nx + 1):
            radius = math.hypot(w / nx, h / ny) * solution.pixel_scale_arcsec / 7200 * 1.02
            if 0 < radius <= 1:
                grids.append((nx * ny, radius, nx, ny))
    if not grids:
        return []
    count, radius, nx, ny = min(grids)
    if count < 2:
        return []
    dx, dy = w / nx, h / ny
    i, j = np.indices((nx, ny)).reshape(2, -1)
    x, y = (i + .5) * dx - .5, (j + .5) * dy - .5
    centers = wcs.pixel_to_world(x, y).icrs
    # Account for unequal pixel scales, shear and projection near the corners.
    for u, v in ((-.5, -.5), (-.5, .5), (.5, -.5), (.5, .5)):
        corners = wcs.pixel_to_world(x + dx * u, y + dy * v).icrs
        extent = centers.separation(corners).deg.max()
        if not math.isfinite(extent) or extent > 1:
            return []
        radius = max(radius, float(extent) + 1e-5)
    return [GaiaCone(float(c.ra.deg), float(c.dec.deg), radius) for c in centers]


def _parse_gaia_tile(text: str) -> tuple[GaiaSource, ...]:
    """Preserve padded 64-bit IDs. Never cache error pages or truncated tables."""
    if not text.endswith("\n") or re.search(r"^#(?!Column).*\b(?:ERROR|OVERFLOW)\b", text, re.M | re.I):
        raise ValueError("Incomplete Gaia tile")
    lines = iter(text.splitlines())
    header = _TILE_FIELDS.replace(",", "\t")
    columns = next((line.strip() for line in lines if line.strip() in (header, header+"\tpmRA\tpmDE")), None)
    if not columns:
        raise ValueError("Missing Gaia columns")
    next(lines, None)  # Units
    if not next(lines, "").startswith("---"):
        raise ValueError("Invalid Gaia table")
    rows = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        if line.count("\t") != columns.count("\t"):
            raise ValueError("Invalid Gaia tile row")
        key, ra, dec, plx, error, mag, color, *pm = line.split("\t")
        source = GaiaSource(int(key), float(ra), float(dec), _optional_float(plx.strip() or None),
                            _optional_float(error.strip() or None), float(mag), _optional_float(color.strip() or None),
                            pmra=_optional_float(pm[0].strip() or None) if pm else None,
                            pmdec=_optional_float(pm[1].strip() or None) if pm else None)
        if not (0 <= source.ra_deg < 360 and -90 <= source.dec_deg <= 90
                and source.g_mag <= _DEFAULT_MAX_G_MAG):
            raise ValueError("Invalid Gaia row")
        rows.append(source)
        if len(rows) >= _TILE_LIMIT:
            raise ValueError("Gaia tile reached the row limit")
    if not rows:
        raise ValueError("No Gaia rows")
    return tuple(rows)


def _fetch_gaia_tile(cone: GaiaCone) -> tuple[GaiaSource, ...]:
    import requests

    # Let the server stream unsorted rows. Sort only once after merging.
    params = {"-source": "I/355/gaiadr3", "-c": f"{cone.ra_deg:010.6f}{cone.dec_deg:+010.6f}",
              "-c.rd": round(cone.radius_deg, 6), "-out": _TILE_FIELDS+",pmRA,pmDE", "Gmag": f"<={_DEFAULT_MAX_G_MAG}",
              "-out.max": _TILE_LIMIT, "-oc.form": "d"}
    with requests.get(f"https://{_HARVARD}/viz-bin/asu-tsv", params=params,
                      timeout=(3, _TILE_TIMEOUT)) as response:
        response.raise_for_status()
        return _parse_gaia_tile(response.text)


def use_wide_gaia(solution: WcsSolveResult) -> bool:
    return (4 <= solution.fov_radius_deg <= 60 and bool(solution.wcs.pixel_shape)
            and not (setting("GAIA_TAP_URL") or "").strip())


def query_gaia_footprint(solution: WcsSolveResult, *, cache: GaiaCatalogCache,
                         allow_network: bool = True,
                         cancel_event: Event | None = None) -> tuple[GaiaSource, ...] | None:
    """Fetch the brightest sources across the frame or request cone fallback."""
    check_cancelled(cancel_event)
    if (setting("GAIA_TAP_URL") or "").strip():
        return None  # Honour explicit TAP priority.
    if use_wide_gaia(solution):
        from .wide_gaia import query_wide_gaia

        return query_wide_gaia(solution, cache, cancel_event, **({} if allow_network else {"allow_network": False}))
    tiles = _gaia_tiles(solution)
    if not tiles:
        return None
    # A union of tiles must never satisfy a later circular cone request.
    local = GaiaCatalogCache(cache.root / f"tiles-v1-g-{_DEFAULT_MAX_G_MAG}")
    deadline = monotonic() + _FOOTPRINT_TIMEOUT

    def read(tile):
        check_cancelled(cancel_event)
        if (cached := local.load(tile)) is not None:
            return cached
        if not allow_network:
            return None
        for attempt in range(2):
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            try:
                rows = _catalog_request(partial(_fetch_gaia_tile, tile),
                                        min(remaining, _TILE_TIMEOUT), cancel_event)
            except (OSError, ValueError, OverflowError) as exc:
                _LOG.debug("Gaia tile failed (%s): %s", type(exc).__name__, str(exc)[:120])
                # VizieR can return a truncated TSV or an error page with HTTP 200.
                if attempt or not (isinstance(exc, ValueError) or _retryable_catalog_error(exc)):
                    break
                continue
            check_cancelled(cancel_event)
            local.store(tile, rows)
            return rows
        return None

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="gaia-tile") as pool:
        parts = list(pool.map(read, tiles))
    check_cancelled(cancel_event)
    missing = parts.count(None)
    if missing:
        _LOG.warning("Gaia missing %d/%d tiles, falling back to cone search", missing, len(tiles))
        return None
    by_id = {row.source_id: row for part in parts for row in part}
    _LOG.info("Gaia DR3: %d tiles, %d unique sources", len(tiles), len(by_id))
    ordered = sorted(by_id.values(), key=lambda row: (row.g_mag, row.source_id))
    return tuple(ordered[:_DEFAULT_ROW_LIMIT])


def query_hipparcos_cone(
    cone: GaiaCone, *, cache: HipparcosCatalogCache | None = None, allow_network: bool = True,
    cancel_event: Event | None = None,
) -> tuple[GaiaSource, ...]:
    """Read the cached Hipparcos cone or query the VizieR new reduction."""
    if not (0 <= cone.ra_deg < 360 and -90 <= cone.dec_deg <= 90 and 0 < cone.radius_deg <= 180):
        raise ValueError("Invalid Hipparcos cone coordinates or radius")
    cache = cache if cache is not None else HipparcosCatalogCache()
    if (sources := cache.load(cone)) is not None:
        return sources
    if not allow_network:
        return ()

    try:
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astroquery.exceptions import RemoteServiceError, TableParseError
        from astroquery.vizier import Vizier
        from requests import RequestException

        catalog = "I/311/hip2"
        options = dict(columns=["HIP", "RArad", "DErad", "Plx", "e_Plx", "Hpmag"], row_limit=-1, timeout=_HIP_TIMEOUT)
        center = SkyCoord(cone.ra_deg, cone.dec_deg, unit="deg", frame="icrs")
        query = dict(radius=cone.radius_deg * u.deg, catalog=catalog, cache=False)
        try:
            tables = _catalog_request(partial(Vizier(**options).query_region, center, **query), _HIP_TIMEOUT, cancel_event)
        except (RequestException, TimeoutError, RemoteServiceError, TableParseError, ExpatError):
            mirror = Vizier(vizier_server=_HARVARD, **options)
            fetch = partial(mirror.query_region, center, **query)
            tables = _catalog_request(fetch, _HIP_TIMEOUT, cancel_event)
        if not tables:
            sources = ()
        else:
            table = tables[catalog]
            # VizieR's numeric RArad/DErad columns are currently in degrees.
            # Honor the returned units so radian-valued mirrors work too.
            ra_name, dec_name = ("RArad", "DErad") if "RArad" in table.colnames else ("RAJ2000", "DEJ2000")
            ra_scale, dec_scale = ((table[name].unit or u.deg).to(u.deg) for name in (ra_name, dec_name))
            sources = tuple(
                GaiaSource(
                    int(row["HIP"]), float(row[ra_name]) * ra_scale, float(row[dec_name]) * dec_scale,
                    _optional_float(row["Plx"]), _optional_float(row["e_Plx"]), _optional_float(row["Hpmag"]),
                )
                for row in table
                if _optional_float(row[ra_name]) is not None and _optional_float(row[dec_name]) is not None
            )
    except CancelledError:
        raise
    except Exception as exc:
        _LOG.warning("Hipparcos VizieR unavailable (%s)", type(exc).__name__)
        return ()
    check_cancelled(cancel_event)
    cache.store(cone, sources)
    return sources


def query_widefield_catalog_stars(
    ra_deg: float, dec_deg: float, *, inner_fov_deg: tuple[float, float],
    outer_radius_deg: float = 12.0, cache_dir: Path = Path(".cache/gaia"),
    row_limit: int = 3500, max_g_mag: float = 13.5, cancel_event: Event | None = None, allow_network: bool = True,
) -> tuple[GaiaSource, ...]:
    """Fetch independently cached, deadline-limited cones. The caller masks the rotated photo."""
    from scipy.spatial import cKDTree

    if not all(0 < f < 180 for f in inner_fov_deg):
        raise ValueError("Invalid inner field of view")
    root = Path(cache_dir) / "widefield"
    # Sub-milliarcsecond differences between resized WCS grids share a cache entry.
    center = round(ra_deg, 8) % 360, round(dec_deg, 8)
    gaia = partial(query_gaia_dr3_cone, GaiaCone(*center, outer_radius_deg),
                   cache=GaiaCatalogCache(root), row_limit=row_limit, max_g_mag=max_g_mag)
    hip = partial(query_hipparcos_cone, GaiaCone(*center, min(22.0, 1.6 * outer_radius_deg)),
                  cache=HipparcosCatalogCache(root / "hipparcos"))
    rows = []
    for name, query in (("gaia_dr3", gaia), ("hipparcos", hip)):
        check_cancelled(cancel_event)
        try:
            rows.extend(replace(s, catalog=name) for s in query(cancel_event=cancel_event, allow_network=allow_network)
                        if math.isfinite(s.ra_deg) and -90 <= s.dec_deg <= 90)
        except CancelledError:
            raise
        except Exception as exc:
            _LOG.warning("Wide-field %s unavailable (%s)", name, type(exc).__name__)
    if not rows:
        return ()
    ra, dec = np.radians([(s.ra_deg, s.dec_deg) for s in rows]).T
    directions = np.column_stack((np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)))
    neighbors = cKDTree(directions).query_pairs(2 * math.sin(math.radians(10 / 3600) / 2),
                                                output_type="ndarray")
    suppressed = set()
    for first, second in neighbors[np.argsort(neighbors[:, 0])]:
        if first not in suppressed:
            suppressed.add(second)
    return tuple(row for i, row in enumerate(rows) if i not in suppressed)


def bailer_jones_distance_pc(
    parallax_mas: float, parallax_error_mas: float, *, length_scale_pc: float = 1350.0,
) -> float:
    """Return the EDSD posterior mode clamped to the scene's usable distances."""
    return float(bailer_jones_distances_pc(
        np.array([parallax_mas]), np.array([parallax_error_mas]), length_scale_pc=length_scale_pc,
    )[0])


def bailer_jones_distances_pc(
    parallax_mas: np.ndarray, parallax_error_mas: np.ndarray, *, length_scale_pc: float = 1350.0,
) -> np.ndarray:
    """Solve the same EDSD cubic for a vector of stars with bounded scratch space."""
    parallax = np.asarray(parallax_mas, dtype=np.float64)
    error = np.asarray(parallax_error_mas, dtype=np.float64)
    if parallax.ndim != 1 or error.shape != parallax.shape:
        raise ValueError("Expected equal-length parallax and error vectors")
    if not (np.isfinite(parallax).all() and np.isfinite(error).all() and (error > 0).all()
            and math.isfinite(length_scale_pc) and length_scale_pc > 0):
        raise ValueError("Parallax must be finite and its error and length scale must be positive and finite")

    # Work in kpc and multiply the cubic by the parallax variance. The
    # astronomical input bounds avoid overflow for extreme floating-point inputs.
    scale = float(np.clip(length_scale_pc / 1000.0, 1e-12, 1e12))
    distances = np.empty_like(parallax)
    batch = 8192
    for start in range(0, len(parallax), batch):
        section = slice(start, start + batch)
        p = np.clip(parallax[section], -1e12, 1e12)
        v = np.float_power(np.clip(error[section], 1e-12, 1e12), 2)
        # np.roots uses this companion matrix for the coefficients
        # (v/scale, -2*v, p, -1). Solve many matrices in one LAPACK call path.
        matrix = np.zeros((len(p), 3, 3))
        matrix[:, 0, :] = np.column_stack((2*v, -p, np.ones_like(v))) / (v / scale)[:, None]
        matrix[:, 1, 0] = matrix[:, 2, 1] = 1.
        roots = np.linalg.eigvals(matrix)
        valid = (np.abs(roots.imag) <= 1e-8) & (roots.real > 0)
        if not valid.any(axis=1).all():
            raise ValueError("No positive real distance mode")
        # In the three-real-root case compare the posterior at every candidate.
        r = np.where(valid, roots.real, 1.)
        inverse = 1. / r
        score = v[:, None] * (2 * np.log(r) - r / scale) + inverse * (p[:, None] - .5 * inverse)
        best = np.argmax(np.where(valid, score, -np.inf), axis=1)
        distances[section] = np.clip(1000. * r[np.arange(len(p)), best], 5., 12000.)
    return distances


def assign_star_depths(
    relative_magnitudes: np.ndarray, *, camera_z: float, seed: int, deeper: bool = False,
) -> np.ndarray:
    """Assign deterministic scene Z values using relative brightness and scatter."""
    magnitudes = np.asarray(relative_magnitudes, dtype=np.float64)
    if magnitudes.ndim != 1 or not np.isfinite(magnitudes).all():
        raise ValueError("relative_magnitudes must be a finite 1-D array")
    if not math.isfinite(camera_z) or camera_z <= 0.0:
        raise ValueError("camera_z must be positive and finite")
    if not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    rng = np.random.default_rng(seed)
    count = magnitudes.size
    n_front = round(0.28 * count)
    n_front_and_mid = round(0.70 * count)

    # Apparent brightness only weakly constrains distance. Scatter mixes stars
    # between bands while allowing bright stars to favor the foreground.
    order = np.argsort(magnitudes + rng.normal(0.0, 1.6, count), kind="stable")
    front_edge = min(0.55, 0.60 * camera_z)
    z = np.empty(count, dtype=np.float32)
    for indices, near, far in (
        (order[:n_front], (0.78 if deeper else 0.72) * camera_z, front_edge),
        (order[n_front:n_front_and_mid], front_edge, -0.55),
        (order[n_front_and_mid:], -0.75, -3.20 if deeper else -2.60),
    ):
        if indices.size:
            quantile = (np.arange(indices.size) + rng.random(indices.size)) / indices.size
            z[indices] = near + (far - near) * quantile
    return z


@dataclass(frozen=True)
class MatchEvidence:
    """Indexed like the detected stars. Zero ID and NaN distances denote estimates."""
    ids: np.ndarray
    pc: np.ndarray
    arcsec: np.ndarray
    snr: np.ndarray
    supplemental: np.ndarray
    matched: np.ndarray
    # G, BP-RP, RA/Dec residuals in arcsec and separation to runner-up.
    metrics: np.ndarray
    query_status: str = ""
    extra_rows: int = 0
    identity: np.ndarray | None = None
    distance: np.ndarray | None = None
    color_used: bool = False
    brightness_used: bool = False
    proper_motion: np.ndarray | None = None  # Gaia (pmra, pmdec) in mas/yr, aligned with the detections


@dataclass(frozen=True)
class StarDepthMatchResult:
    z: np.ndarray
    confidences: np.ndarray
    source_codes: np.ndarray
    matched_count: int
    gaia_parallax_count: int
    hipparcos_parallax_count: int = 0
    evidence: MatchEvidence | None = None


def projected_star_z(log_distance, log_anchor, camera_z):
    offset = log_anchor - log_distance
    limit = np.where(offset >= 0.0, 0.78 * camera_z, 3.20)
    return limit * np.tanh(offset / limit)


def match_stars_to_gaia(
    peak_xy: np.ndarray,
    relative_magnitudes: np.ndarray,
    wcs: WCS,
    sources: Sequence[GaiaSource],
    *,
    camera_z: float,
    seed: int,
    match_radius_arcsec: float = 6.0,
    min_parallax_snr: float = 3.0,
    nebula_distance_pc: float | None = None,
    hipparcos_sources: Sequence[GaiaSource] | None = None,
    deeper: bool = False,
) -> StarDepthMatchResult:
    """Prefer usable Gaia parallaxes, supplement them with Hipparcos, and estimate the rest."""
    from astropy.coordinates import SkyCoord

    z = assign_star_depths(relative_magnitudes, camera_z=camera_z, seed=seed, deeper=deeper)
    xy = np.asarray(peak_xy, dtype=np.float64)
    if xy.shape != (len(z), 2):
        raise ValueError("peak_xy must have shape (number of magnitudes, 2)")
    for name, value in (
        ("match_radius_arcsec", match_radius_arcsec), ("min_parallax_snr", min_parallax_snr),
        ("nebula_distance_pc", nebula_distance_pc),
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite")
    confidences = np.full(len(z), ESTIMATED_DEPTH_CONFIDENCE, dtype=np.float32)
    source_codes = np.full(len(z), ESTIMATED_DEPTH_SOURCE, dtype=np.uint8)

    detections = np.flatnonzero(np.isfinite(xy).all(axis=1))
    if (not len(sources) and hipparcos_sources is None) or not detections.size:
        return StarDepthMatchResult(z, confidences, source_codes, 0, 0)
    sky = wcs.celestial.pixel_to_world(*xy[detections].T).icrs
    # Discard source-frame attributes retained by SkyCoord after transformation.
    # Spherical offsets require the same frame attributes as the ICRS catalog.
    sky = SkyCoord(sky.frame, copy=False)
    valid = np.isfinite(sky.ra.deg) & np.isfinite(sky.dec.deg)
    detections = detections[valid]
    if not detections.size:
        return StarDepthMatchResult(z, confidences, source_codes, 0, 0)
    log_distances = np.zeros(len(z))
    matched = np.zeros(len(z), dtype=bool)
    evidence = MatchEvidence(np.zeros(len(z), np.int64), np.full(len(z), np.nan),
                             np.full(len(z), np.nan), np.zeros(len(z)), np.zeros(len(z), bool), matched,
                             np.full((len(z), 5), np.nan), proper_motion=np.full((len(z), 2), np.nan))
    for rows, code in ((sources, GAIA_DR3_DEPTH_SOURCE), (hipparcos_sources, HIPPARCOS_DEPTH_SOURCE)):
        catalog = [
            source for source in (() if rows is None else rows)
            if math.isfinite(source.ra_deg) and -90 <= source.dec_deg <= 90
        ]
        if not catalog or not np.any(source_codes[detections] == ESTIMATED_DEPTH_SOURCE):
            continue
        # Feeding Python lists to SkyCoord triggers per-element unit conversion.
        ra = np.fromiter((row.ra_deg for row in catalog), dtype=float, count=len(catalog))
        dec = np.fromiter((row.dec_deg for row in catalog), dtype=float, count=len(catalog))
        catalog_sky = SkyCoord(ra, dec, unit="deg", frame="icrs")
        nearest, separation, _ = sky[valid].match_to_catalog_sky(catalog_sky)
        # Reserve each ID for its closest detection, even if Gaia already
        # supplied that detection's depth. Do not transfer it to a nearby halo.
        candidates = np.flatnonzero(separation.arcsec <= match_radius_arcsec)
        ordered = candidates[np.argsort(separation.arcsec[candidates], kind="stable")]
        seen: set[int] = set()
        winners = []
        for i in ordered:
            source_id = catalog[nearest[i]].source_id
            if source_id not in seen and source_codes[detections[i]] == ESTIMATED_DEPTH_SOURCE:
                winners.append(i)
            seen.add(source_id)
        if not winners:
            continue
        indices = detections[winners]
        matched[indices] = True
        selected = [catalog[index] for index in nearest[winners]]
        parallax = np.asarray([source.parallax_mas for source in selected], dtype=np.float64)
        error = np.asarray([source.parallax_error_mas for source in selected], dtype=np.float64)
        usable = np.isfinite(parallax) & (parallax > 0) & np.isfinite(error) & (error > 0)
        snr = np.divide(parallax, error, out=np.zeros_like(parallax), where=usable)
        good = usable & (snr >= min_parallax_snr)
        indices = indices[good]
        log_distances[indices] = np.log(bailer_jones_distances_pc(parallax[good], error[good]))
        evidence.ids[indices] = np.asarray([row.source_id for row in selected], np.int64)[good]
        evidence.pc[indices] = np.exp(log_distances[indices])
        evidence.arcsec[indices] = separation.arcsec[np.asarray(winners)[good]]
        evidence.snr[indices] = snr[good]
        if len(indices):
            from scipy.spatial import cKDTree
            picked = np.asarray(winners)[good]
            detected = sky[valid][picked]
            reference = catalog_sky[nearest[picked]]
            delta = detected.spherical_offsets_to(reference)
            tree = cKDTree(catalog_sky.cartesian.xyz.value.T)
            second = tree.query(detected.cartesian.xyz.value.T, k=2)[0][:, 1]
            evidence.metrics[indices, :2] = np.asarray([(s.g_mag, s.bp_rp) for s in selected], float)[good]
            evidence.proper_motion[indices] = np.asarray([(s.pmra, s.pmdec) for s in selected], float)[good]
            evidence.metrics[indices, 2:4] = np.column_stack([v.arcsec for v in delta])
            evidence.metrics[indices, 4] = np.rad2deg(2*np.arcsin(np.minimum(second/2, 1))) * 3600
        strength = np.maximum(0.0, (snr[good] - 1.5) / 3.5)
        confidences[indices] = 0.25 + 0.10 * np.minimum(strength, math.sqrt(7.4))**2
        source_codes[indices] = code

    measured = source_codes != ESTIMATED_DEPTH_SOURCE
    if measured.any():
        log_distance = log_distances[measured]
        if nebula_distance_pc is None:
            log_anchor = np.clip(np.median(log_distance), math.log(200.0), math.log(2500.0))
        else:
            log_anchor = math.log(nebula_distance_pc)
        # Both sides cross the nebula plane with unit slope and approach their
        # respective scene limits as the log-distance difference grows.
        z[measured] = projected_star_z(log_distance, log_anchor, camera_z)
    return StarDepthMatchResult(
        z, confidences, source_codes, int(matched.sum()),
        int(np.count_nonzero(source_codes == GAIA_DR3_DEPTH_SOURCE)),
        int(np.count_nonzero(source_codes == HIPPARCOS_DEPTH_SOURCE)),
        evidence,
    )
