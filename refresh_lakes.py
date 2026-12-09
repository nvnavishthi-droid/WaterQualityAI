"""Preload recent complete observations for every bundled lake.

Run `python refresh_lakes.py` from the project root. The dashboard also refreshes
on access, so this is useful for initial deployment or an external scheduler.
"""
import argparse
import json
from pathlib import Path
import tomllib

from satellite_refresh import ObservationService


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="waterqualityai-504507")
    parser.add_argument("--force", action="store_true", help="Ignore the six-hour check cache")
    parser.add_argument("--cache-dir", default="outputs/recent_locations")
    args = parser.parse_args()
    import ee

    secrets_path = Path(".streamlit/secrets.toml")
    config = tomllib.loads(secrets_path.read_text()) if secrets_path.exists() else {}
    token = config.get("EARTHENGINE_REFRESH_TOKEN")
    if token:
        from google.oauth2.credentials import Credentials
        credentials = Credentials(token=None, refresh_token=token,
                                  token_uri="https://oauth2.googleapis.com/token",
                                  client_id=ee.oauth.CLIENT_ID,
                                  client_secret=ee.oauth.CLIENT_SECRET,
                                  scopes=ee.oauth.SCOPES)
        ee.Initialize(credentials=credentials, project=args.project)
    else:
        ee.Initialize(project=args.project)

    service = ObservationService(args.cache_dir, lambda: (True, None))
    failures = []
    locations = sorted(Path("outputs/locations").glob("*/analysis.json"))
    if not locations:
        parser.error("No saved lake definitions found under outputs/locations")
    for definition in locations:
        saved = json.loads(definition.read_text())
        name = saved["study_area"]
        try:
            result = service.get(name, saved["latitude"], saved["longitude"],
                                 saved.get("buffer_km", 5), force=args.force)
            if result.get("refresh_error"):
                raise RuntimeError(result["refresh_error"])
            analysis = result["analysis"]
            print(json.dumps({"lake": name,
                              "date": analysis["sentinel2"]["image_date"],
                              "water_percent": analysis["water_detection"]["water_area_percentage"],
                              "checked_at": result["last_checked_at"]}), flush=True)
        except Exception as exc:
            failures.append(name)
            print(f"{name}: refresh failed ({type(exc).__name__}). Previous complete data retained.",
                  flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
