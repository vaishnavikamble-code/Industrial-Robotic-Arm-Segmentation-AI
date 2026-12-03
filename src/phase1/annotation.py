
import json
import time
import hashlib
import re
from pathlib import Path
from io import BytesIO

import requests
from PIL import Image
from tqdm import tqdm


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_FILE = RAW_DIR / "source_metadata.json"

TARGET_IMAGES = 150
IMAGE_WIDTH = 1600

# Wait between image downloads
REQUEST_DELAY = 5

API_URL = "https://commons.wikimedia.org/w/api.php"

SEARCH_TERMS = [
    '"industrial robotic arm"',
    '"industrial robot arm"',
    '"robotic arm factory"',
    '"robot arm manufacturing"',
    '"KUKA industrial robot"',
    '"ABB industrial robot"',
    '"FANUC industrial robot"',
    '"Yaskawa industrial robot"',
    '"robot manipulator industry"',
    '"SCARA robot"',
]


# ==========================================
# HTTP SESSION
# ==========================================

session = requests.Session()

session.headers.update({
    "User-Agent": "AugleAIInternAssignment/1.0 (educational image collection)"
})


# ==========================================
# LOAD AND SAVE METADATA
# ==========================================

def load_metadata():

    if METADATA_FILE.exists():

        try:
            with open(METADATA_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, list):
                return data

        except (json.JSONDecodeError, OSError) as error:
            print(f"Metadata read error: {error}")

    return []


def save_metadata(records):

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==========================================
# VALIDATE EXISTING IMAGES
# ==========================================

def get_existing_images(records):

    valid_records = []
    hashes = set()

    for record in records:

        filename = record.get("filename")

        if not filename:
            continue

        image_path = RAW_DIR / filename

        if not image_path.is_file():
            continue

        try:

            with Image.open(image_path) as image:
                image.verify()

            digest = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            if digest in hashes:
                continue

            hashes.add(digest)

            record["sha256"] = digest
            valid_records.append(record)

        except Exception as error:

            print(f"Invalid image skipped: {filename} - {error}")

    return valid_records, hashes


# ==========================================
# IMAGE NUMBER GENERATOR
# ==========================================

def get_next_image_number():

    numbers = []

    for path in RAW_DIR.iterdir():

        match = re.match(r"image_(\d+)\.", path.name)

        if match:
            numbers.append(int(match.group(1)))

    return max(numbers, default=0) + 1


# ==========================================
# API REQUEST WITH RATE-LIMIT HANDLING
# ==========================================

def api_request(params):

    for attempt in range(5):

        try:

            response = session.get(
                API_URL,
                params=params,
                timeout=45
            )

            if response.status_code == 429:

                retry_after = response.headers.get("Retry-After", "600")

                try:
                    wait = max(600, int(retry_after))
                except ValueError:
                    wait = 600

                print(f"API rate limit reached. Waiting {wait} seconds...")
                time.sleep(wait)
                continue

            response.raise_for_status()

            return response.json()

        except requests.RequestException as error:

            wait = 15 * (attempt + 1)

            print(f"API error: {error}")
            print(f"Retrying in {wait} seconds...")

            time.sleep(wait)

    print("API request failed after multiple attempts.")
    return None


# ==========================================
# DOWNLOAD IMAGE
# ==========================================


def download_image(image_url):

    for attempt in range(3):

        try:
            time.sleep(REQUEST_DELAY)

            response = session.get(
                image_url,
                timeout=60
            )

            if response.status_code == 429:

                retry_after = response.headers.get("Retry-After", "600")

                try:
                    wait = max(600, int(retry_after))
                except ValueError:
                    wait = 600

                print(f"Image server rate limited. Waiting {wait} seconds...")
                time.sleep(wait)
                continue

            response.raise_for_status()

            image = Image.open(BytesIO(response.content))
            image.load()

            if image.width < 400 or image.height < 300:
                return None

            # Convert to RGB and calculate hash from saved JPEG data
            image = image.convert("RGB")

            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=95)

            jpeg_bytes = buffer.getvalue()

            digest = hashlib.sha256(jpeg_bytes).hexdigest()

            return image, digest

        except requests.RequestException as error:
            print(f"Download error: {error}")

        except Exception as error:
            print(f"Invalid image: {error}")
            return None

        if attempt < 2:
            time.sleep(30)

    return None



# ==========================================
# SEARCH AND COLLECT IMAGES
# ==========================================

def search_images(search_term, records, hashes):

    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": search_term,
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
        "iiurlwidth": IMAGE_WIDTH,
        "maxlag": 5,
    }

    while len(records) < TARGET_IMAGES:

        data = api_request(params)

        if not data:
            break

        pages = data.get(
            "query", {}
        ).get(
            "pages", {}
        )

        if not pages:
            print("No more search results for this term.")
            break

        for page in tqdm(
            pages.values(),
            desc="Collecting images"
        ):

            if len(records) >= TARGET_IMAGES:
                break

            info_list = page.get("imageinfo", [])

            if not info_list:
                continue

            info = info_list[0]

            image_url = (
                info.get("thumburl")
                or info.get("url")
            )

            if not image_url:
                continue

            result = download_image(image_url)

            if result is None:
                continue

            image, digest = result

            if digest in hashes:
                continue

            # Save all downloaded images as JPEG
            image = image.convert("RGB")

            image_number = get_next_image_number()

            filename = f"image_{image_number:03d}.jpg"

            image_path = RAW_DIR / filename

            image.save(
                image_path,
                format="JPEG",
                quality=95
            )

            metadata = info.get("extmetadata", {})

            record = {
                "id": len(records) + 1,
                "filename": filename,
                "source": "Wikimedia Commons",
                "source_page": (
                    "https://commons.wikimedia.org/wiki/"
                    + page["title"].replace(" ", "_")
                ),
                "title": page["title"],
                "width": image.width,
                "height": image.height,
                "sha256": hashlib.sha256(
                    image_path.read_bytes()
                ).hexdigest(),
                "artist": metadata.get(
                    "Artist", {}
                ).get("value", ""),
                "license": metadata.get(
                    "LicenseShortName", {}
                ).get("value", ""),
                "license_url": metadata.get(
                    "LicenseUrl", {}
                ).get("value", ""),
            }

            records.append(record)

            hashes.add(digest)
            hashes.add(record["sha256"])

            save_metadata(records)

            print(
                f"Collected {len(records)}/{TARGET_IMAGES}: {filename}"
            )

        if "continue" not in data:
            break

        params.update(data["continue"])


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    records = load_metadata()

    records, hashes = get_existing_images(records)

    save_metadata(records)

    print("\n" + "=" * 50)
    print("INDUSTRIAL ROBOTIC ARM IMAGE COLLECTOR")
    print("=" * 50)

    print(f"Existing valid images: {len(records)}")
    print(f"Target images: {TARGET_IMAGES}")

    if len(records) >= TARGET_IMAGES:

        print("Target already reached!")
        return

    for term in SEARCH_TERMS:

        if len(records) >= TARGET_IMAGES:
            break

        print("\nSearching:", term)

        search_images(
            term,
            records,
            hashes
        )

    print("\n" + "=" * 50)
    print("COLLECTION SUMMARY")
    print("=" * 50)

    print(f"Images collected: {len(records)}/{TARGET_IMAGES}")
    print(f"Remaining: {max(0, TARGET_IMAGES - len(records))}")

    print(f"Image folder: {RAW_DIR}")
    print(f"Metadata file: {METADATA_FILE}")

    print("=" * 50)


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":
    main()
