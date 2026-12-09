"""Recent Sentinel-2 observations and an atomic, per-location result cache.

Historical research files are never overwritten. Every cache generation holds
the analysis, RGB image and water mask from one scene; only a complete generation
can become the current result. Earth Engine is imported lazily for offline tests.
"""

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import threading
import uuid

import requests
from PIL import Image

SENTINEL_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
LOOKBACK_DAYS = 180
REFRESH_SECONDS = 6 * 60 * 60
RETRY_SECONDS = 10 * 60
MAX_SCENE_CLOUD = 20
MAX_LOCAL_CLOUD = 5
MIN_COVERAGE = 90
NDWI_THRESHOLD = 0.0
POLICY_VERSION = 1


class RefreshError(RuntimeError):
    """No complete recent result is available after a refresh attempt."""


def utc_now():
    return datetime.now(timezone.utc)


def iso_time(value):
    return value.astimezone(timezone.utc).isoformat()


def parse_time(value):
    try:
        result = datetime.fromisoformat(value)
        return result if result.tzinfo else result.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def search_window(now=None):
    """Use an exclusive end at tomorrow's UTC midnight, including today."""
    today = (now or utc_now()).astimezone(timezone.utc).date()
    return (today - timedelta(days=LOOKBACK_DAYS)).isoformat(), (
        today + timedelta(days=1)
    ).isoformat()


def location_key(study_area, latitude, longitude, buffer_km):
    values = (latitude, longitude, buffer_km)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("Coordinates and buffer must be finite numbers.")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Coordinates are outside the supported range.")
    if not 1 <= buffer_km <= 20:
        raise ValueError("Study buffer must be between 1 and 20 km.")
    query = [str(study_area).strip(), float(latitude), float(longitude),
             float(buffer_km), POLICY_VERSION]
    return hashlib.sha256(json.dumps(query).encode()).hexdigest()[:24]


def find_best_sentinel_image(latitude, longitude, buffer_km, now=None):
    """Find the newest scene passing coverage and local cloud/shadow checks.

    Do not rank by lowest cloud first: that can choose a much older scene.
    Missing pixels count against coverage, including outside a tile footprint.
    """
    import ee

    location_key("", latitude, longitude, buffer_km)
    start, end = search_window(now)
    point = ee.Geometry.Point([longitude, latitude])
    region = point.buffer(buffer_km * 1000).bounds()
    collection = (ee.ImageCollection(SENTINEL_COLLECTION)
                  .filterBounds(point).filterDate(start, end)
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_SCENE_CLOUD)))

    def screen(image):
        valid = (image.select(["B2", "B3", "B4", "B8", "B11"])
                 .mask().reduce(ee.Reducer.min()).unmask(0, False))
        scl = image.select("SCL")
        cloud = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))
        fractions = (ee.Image.cat([valid.rename("coverage"),
                                   cloud.unmask(0, False).rename("cloud")])
                     .reduceRegion(reducer=ee.Reducer.mean(), geometry=region,
                                   scale=20, maxPixels=1e8))
        return image.set({
            "roi_coverage": ee.Number(fractions.get("coverage")).multiply(100),
            "roi_cloud": ee.Number(fractions.get("cloud")).multiply(100),
        })

    usable = (collection.map(screen)
              .filter(ee.Filter.gte("roi_coverage", MIN_COVERAGE))
              .filter(ee.Filter.lte("roi_cloud", MAX_LOCAL_CLOUD))
              .sort("system:time_start", False))
    # One server request returns either an empty object or the scene metadata.
    first = ee.Image(usable.first())
    info = ee.Dictionary(ee.Algorithms.If(
        usable.size().gt(0),
        ee.Dictionary({"image_id": first.get("system:index"),
                       "image_date": first.date().format("YYYY-MM-dd"),
                       "cloud": first.get("CLOUDY_PIXEL_PERCENTAGE"),
                       "coverage": first.get("roi_coverage"),
                       "local_cloud": first.get("roi_cloud")}),
        ee.Dictionary({}),
    )).getInfo()
    if not info:
        return None

    raw = ee.Image(SENTINEL_COLLECTION + "/" + info["image_id"])
    # Exclude no-data, saturation, shadows, clouds, cirrus and snow from both
    # the calculations and visualizations, so their pixels describe one scene.
    clear = raw.select("SCL").remap([0, 1, 3, 8, 9, 10, 11], [0] * 7, 1)
    valid = raw.select(["B2", "B3", "B4", "B8", "B11"]).mask().reduce(ee.Reducer.min())
    info.update({"image": raw.updateMask(clear).updateMask(valid),
                 "study_region": region, "search_start": start,
                 "search_end": end,
                 "selection_rule": "Newest scene with >=90% study coverage, "
                 "<20% scene cloud and <=5% local cloud/shadow; "
                 "unusable pixels excluded"})
    return info


def create_live_analysis(image, study_region, study_area, latitude, longitude,
                         buffer_km, image_date, cloud_percentage,
                         coverage_percentage, image_id, selection_rule):
    import ee

    green, red, nir, swir = [image.select(b) for b in ("B3", "B4", "B8", "B11")]
    ndwi = green.subtract(nir).divide(green.add(nir)).rename("NDWI")
    mndwi = green.subtract(swir).divide(green.add(swir)).rename("MNDWI")
    water = ndwi.gt(NDWI_THRESHOLD).rename("water")
    valid = ee.Image.constant(1).updateMask(image.select("B4").mask()).rename("valid")
    pixels = (ee.Image.cat([water, valid])
              .reduceRegion(reducer=ee.Reducer.sum(), geometry=study_region,
                            scale=10, maxPixels=1e8).getInfo())
    water_pixels, total_pixels = pixels.get("water"), pixels.get("valid")
    reducer = ee.Reducer.mean().combine(ee.Reducer.minMax(), sharedInputs=True)
    indices = (ee.Image.cat([ndwi, mndwi]).updateMask(water)
               .reduceRegion(reducer=reducer, geometry=study_region,
                             scale=20, maxPixels=1e8).getInfo())
    bands = (ee.Image.cat([green, red, nir, swir]).updateMask(water)
             .reduceRegion(reducer=ee.Reducer.mean(), geometry=study_region,
                           scale=20, maxPixels=1e8).getInfo())
    return {
        "study_area": study_area, "latitude": latitude, "longitude": longitude,
        "buffer_km": buffer_km,
        "sentinel2": {"collection": SENTINEL_COLLECTION,
                      "image_id": SENTINEL_COLLECTION + "/" + image_id,
                      "image_date": image_date, "cloud_percentage": cloud_percentage,
                      "coverage_percentage": coverage_percentage,
                      "selection_rule": selection_rule},
        "water_detection": {"threshold": "NDWI > 0.0", "water_pixels": water_pixels,
                            "total_pixels": total_pixels,
                            "water_area_percentage": (water_pixels / total_pixels * 100
                              if total_pixels and water_pixels is not None else None)},
        "indices": {name: {"minimum": indices.get(name + "_min"),
                           "maximum": indices.get(name + "_max"),
                           "mean": indices.get(name + "_mean")}
                    for name in ("NDWI", "MNDWI")},
        "spectral_bands": {label: {"mean": bands.get(band)} for band, label in
                           [("B3", "B3_green"), ("B4", "B4_red"),
                            ("B8", "B8_nir"), ("B11", "B11_swir")]},
    }


def download_visual_images(image, study_region, output_dir):
    """Download bounded PNG previews; measurements retain their native scales."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    green, nir = image.select("B3"), image.select("B8")
    water = green.subtract(nir).divide(green.add(nir)).gt(NDWI_THRESHOLD)
    visualizations = {
        "rgb.png": image.visualize(bands=["B4", "B3", "B2"], min=0, max=3000),
        "water_mask.png": water.visualize(min=0, max=1, palette=["ffffff", "0064ff"]),
    }
    for filename, visual in visualizations.items():
        url = visual.getThumbURL({"region": study_region, "dimensions": 1200,
                                  "format": "png"})
        response = requests.get(url, timeout=(15, 180))
        response.raise_for_status()
        path = destination / filename
        path.write_bytes(response.content)
        with Image.open(path) as picture:
            picture.verify()


class ObservationService:
    """Refresh at most every six hours, with explicit force-refresh and fallback."""

    def __init__(self, cache_root, initialize, *, selector=None, analyzer=None,
                 downloader=None, clock=utc_now):
        self.root = Path(cache_root)
        self.initialize = initialize
        self.selector = selector or find_best_sentinel_image
        self.analyzer = analyzer or create_live_analysis
        self.downloader = downloader or download_visual_images
        self.clock = clock
        self._locks = {}
        self._guard = threading.Lock()

    def _lock(self, key):
        with self._guard:
            return self._locks.setdefault(key, threading.RLock())

    @staticmethod
    def _read_json(path):
        try:
            data = json.loads(path.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _publish(path, data):
        temporary = path.with_name(".pending-" + uuid.uuid4().hex + ".json")
        try:
            temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _load(self, folder, manifest):
        if manifest.get("policy_version") != POLICY_VERSION:
            return None
        generation = manifest.get("generation", "")
        if not generation or Path(generation).name != generation:
            return None
        bundle = folder / generation
        if not isinstance(manifest.get("sha256"), dict):
            return None
        try:
            for name in ("analysis.json", "rgb.png", "water_mask.png"):
                checksum = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
                if checksum != manifest.get("sha256", {}).get(name):
                    return None
            analysis = json.loads((bundle / "analysis.json").read_text())
            if analysis["sentinel2"]["image_id"] != manifest["image_id"]:
                return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return {"analysis": analysis, "rgb_png": str(bundle / "rgb.png"),
                "water_mask_png": str(bundle / "water_mask.png"),
                "last_checked_at": manifest.get("checked_at"),
                "last_attempt_at": manifest.get("attempted_at"),
                "refresh_error": manifest.get("error")}

    def get(self, study_area, latitude, longitude, buffer_km, *, force=False):
        key = location_key(study_area, latitude, longitude, buffer_km)
        with self._lock(key):
            return self._get(key, study_area, latitude, longitude, buffer_km, force)

    def _get(self, key, study_area, latitude, longitude, buffer_km, force):
        now = self.clock()
        folder = self.root / key
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "current.json"
        manifest = self._read_json(path)
        cached = self._load(folder, manifest)
        checked = parse_time(manifest.get("checked_at"))
        attempted = parse_time(manifest.get("attempted_at"))
        failed_recently = (manifest.get("error") and attempted and
                           0 <= (now - attempted).total_seconds() < RETRY_SECONDS)
        fresh = (cached and checked and not manifest.get("error") and
                 0 <= (now - checked).total_seconds() < REFRESH_SECONDS)
        if not force and (fresh or failed_recently):
            if cached:
                return cached
            raise RefreshError(manifest.get("error", "Recent imagery is unavailable."))
        manifest["attempted_at"] = iso_time(now)
        try:
            ok, error = self.initialize()
            if not ok:
                raise RefreshError("Google Earth Engine could not be reached or authenticated.")
            best = self.selector(latitude, longitude, buffer_km, now=now)
            if best is None:
                raise RefreshError("No usable Sentinel-2 scene passed the coverage and "
                                   "cloud checks in the last 180 days.")
            acquired = datetime.strptime(best["image_date"], "%Y-%m-%d").date()
            if acquired > now.astimezone(timezone.utc).date():
                raise RefreshError("The scene has a future acquisition date.")
            scene_id = SENTINEL_COLLECTION + "/" + best["image_id"]
            if cached and scene_id != manifest.get("image_id"):
                old_date = cached["analysis"]["sentinel2"]["image_date"]
                if best["image_date"] < old_date:
                    raise RefreshError("The search returned an older scene; the last result was retained.")
            if not cached or scene_id != manifest.get("image_id"):
                staging = Path(tempfile.mkdtemp(prefix=".pending-", dir=folder))
                try:
                    analysis = self.analyzer(
                        image=best["image"], study_region=best["study_region"],
                        study_area=study_area, latitude=latitude, longitude=longitude,
                        buffer_km=buffer_km, image_date=best["image_date"],
                        cloud_percentage=best["cloud"], coverage_percentage=best["coverage"],
                        image_id=best["image_id"], selection_rule=best["selection_rule"])
                    if (analysis["sentinel2"]["image_id"] != scene_id or
                            analysis["sentinel2"]["image_date"] != best["image_date"]):
                        raise RefreshError("Analysis and imagery refer to different scenes.")
                    analysis["sentinel2"].update({
                        "local_cloud_percentage": best["local_cloud"],
                        "search_start": best["search_start"], "search_end": best["search_end"],
                    })
                    analysis["processing"] = {"policy_version": POLICY_VERSION,
                                               "processed_at": iso_time(now),
                                               "cloud_shadow_masked": True,
                                               "index_statistics_scale_m": 20}
                    self.downloader(best["image"], best["study_region"], staging)
                    (staging / "analysis.json").write_text(
                        json.dumps(analysis, indent=2, allow_nan=False))
                    hashes = {}
                    for name in ("analysis.json", "rgb.png", "water_mask.png"):
                        hashes[name] = hashlib.sha256((staging / name).read_bytes()).hexdigest()
                    generation = best["image_date"] + "-" + uuid.uuid4().hex[:12]
                    staging.rename(folder / generation)
                    manifest.update({"generation": generation, "sha256": hashes,
                                     "image_id": scene_id, "policy_version": POLICY_VERSION})
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
            manifest.update({"checked_at": iso_time(now), "error": None})
            self._publish(path, manifest)
            return self._load(folder, manifest)
        except Exception as exc:
            # Do not change the generation pointer unless every artifact succeeded.
            # On a failed publication, re-read the last known complete pointer.
            previous = self._read_json(path)
            # HTTP errors can include temporary download tokens in their URLs.
            message = (str(exc) if isinstance(exc, RefreshError) else
                       f"Satellite imagery could not be refreshed ({type(exc).__name__}). Please retry.")
            previous.update({"attempted_at": iso_time(now), "error": message})
            self._publish(path, previous)
            fallback = self._load(folder, previous)
            if fallback:
                return fallback
            raise RefreshError(message) from exc


def next_check_at(result):
    """An open dashboard retries failures sooner than successful checks."""
    if result.get("refresh_error"):
        checked, seconds = parse_time(result.get("last_attempt_at")), RETRY_SECONDS
    else:
        checked, seconds = parse_time(result.get("last_checked_at")), REFRESH_SECONDS
    return (checked + timedelta(seconds=seconds)).timestamp() if checked else 0
