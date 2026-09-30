"""Download communication towers and runways around three Croatian airports from OpenStreetMap.

The committed CSV files in data/osm were fetched on 30 Sep 2026; rerunning this script
fetches the current map, which may differ.
"""

import csv
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HEADERS = {"Accept": "application/json", "User-Agent": "SkySIM/1.0 (research script)"}
OUT = Path(__file__).resolve().parent.parent / "data" / "osm"

AIRPORTS = {"LDSP": (43.5389, 16.2980), "LDDU": (42.5614, 18.2682), "LDZA": (45.7429, 16.0688)}
BOX_HALF_SIZE_KM = 15
RUNWAY_SEARCH_RADIUS_M = 5000
RETRIES = 4
PAUSE_S = 3


def bounding_box(lat, lon, km=BOX_HALF_SIZE_KM):
    dlat = km / 111.0
    dlon = km / (111.0 * math.cos(math.radians(lat)))

    return f"{lat - dlat:.5f},{lon - dlon:.5f},{lat + dlat:.5f},{lon + dlon:.5f}"


def query(overpass_ql):
    body = urllib.parse.urlencode({"data": overpass_ql}).encode()
    for attempt in range(RETRIES):
        try:
            request = urllib.request.Request(OVERPASS_URL, data=body, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.loads(response.read())
        except OSError as error:
            # Overpass often answers 429 or 504 under load; back off and retry.
            print(f"Overpass error ({error}), retrying")
            time.sleep(10 * (attempt + 1))

    raise SystemExit("Overpass did not answer")


def towers(lat, lon):
    box = bounding_box(lat, lon)
    elements = query(
        f"""[out:json][timeout:120];
(nwr["tower:type"="communication"]({box});
 nwr["communication:mobile_phone"]({box});
 nwr["man_made"="mast"]({box});
 nwr["man_made"="tower"]["tower:type"="communication"]({box});
 nwr["man_made"="antenna"]({box}););
out center tags;"""
    )["elements"]

    for element in elements:
        position = element if "lat" in element else element.get("center", {})
        tags = ";".join(f"{k}={v}" for k, v in element.get("tags", {}).items())
        yield [f"{element['type']}/{element['id']}", position.get("lat"), position.get("lon"), tags]


def bearing_deg(a, b):
    y = math.sin(math.radians(b["lon"] - a["lon"])) * math.cos(math.radians(b["lat"]))
    x = math.cos(math.radians(a["lat"])) * math.sin(math.radians(b["lat"])) - math.sin(
        math.radians(a["lat"])
    ) * math.cos(math.radians(b["lat"])) * math.cos(math.radians(b["lon"] - a["lon"]))

    return (math.degrees(math.atan2(y, x)) + 360) % 360


def runways(code, lat, lon):
    elements = query(
        f"""[out:json][timeout:60];way["aeroway"="runway"](around:{RUNWAY_SEARCH_RADIUS_M},{lat},{lon});out geom tags;"""
    )["elements"]

    for element in elements:
        first, last = element["geometry"][0], element["geometry"][-1]
        heading = round(bearing_deg(first, last), 1)
        yield [code, element["tags"].get("ref", ""), first["lat"], first["lon"], last["lat"], last["lon"], heading]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runway_rows = []

    for code, (lat, lon) in AIRPORTS.items():
        write_csv(OUT / f"towers_{code}.csv", ["id", "lat", "lon", "tags"], list(towers(lat, lon)))
        time.sleep(PAUSE_S)
        runway_rows += list(runways(code, lat, lon))
        time.sleep(PAUSE_S)

    write_csv(OUT / "runways.csv", ["airport", "rwy", "lat1", "lon1", "lat2", "lon2", "heading"], runway_rows)


if __name__ == "__main__":
    main()
