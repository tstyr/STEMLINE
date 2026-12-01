"""Match detached file metadata to exact-version lyrics without sending audio."""
import math
from pathlib import Path
import re
import unicodedata


def track_metadata(path, name):
    from mutagen import File, MutagenError

    metadata = {}
    try:
        media = File(path, easy=True)
        if media is not None:
            tags = media.tags or {}
            for key in ("title", "artist", "album"):
                values = tags.get(key) or []
                if values:
                    metadata[key] = str(values[0]).strip()[:180]
            duration = getattr(media.info, "length", None)
            if duration and math.isfinite(duration):
                metadata["duration"] = float(duration)
    except (MutagenError, ValueError, OSError):
        pass
    if not metadata.get("title") and not metadata.get("artist"):
        parts = re.split(r"\s+[\-–—]\s+", Path(name).stem, maxsplit=1)
        if len(parts) == 2:
            metadata.update(artist=parts[0].strip()[:180], title=parts[1].strip()[:180])
    return metadata


def lookup(metadata):
    import httpx

    if not metadata or not all(metadata.get(k) for k in ("title", "artist", "duration")):
        return None
    params = {"track_name": metadata["title"], "artist_name": metadata["artist"],
              "duration": round(metadata["duration"])}
    if metadata.get("album"):
        params["album_name"] = metadata["album"]
    try:
        response = httpx.get("https://lrclib.net/api/get", params=params, timeout=8,
                             headers={"User-Agent": "STEMLINE/0.4 (https://github.com/tstyr/STEMLINE)"})
        response.raise_for_status()
        item = response.json()
        normalized = lambda value: " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())
        if (item.get("instrumental") or abs(float(item["duration"])-metadata["duration"]) > 2
                or normalized(item["trackName"]) != normalized(metadata["title"])
                or normalized(item["artistName"]) != normalized(metadata["artist"])):
            return None
        text = item.get("syncedLyrics") or item.get("plainLyrics")
        return text if isinstance(text, str) and 0 < len(text.strip()) <= 20000 else None
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None
