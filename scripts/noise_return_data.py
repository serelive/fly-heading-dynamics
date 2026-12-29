"""Fetch the public inputs for noise_return*.py (requires requests, h5py and NumPy).

Usage: python scripts/noise_return_data.py CACHE_DIRECTORY

Only the behavioural and fluorescence arrays are read from the multi-GB NWB
files. From each Figshare archive, retain just the MAT files used for analysis.
Existing files are checked and reused. The analysis can then run offline.
"""

import hashlib
import io
import re
import sys
import zipfile
import zlib
from pathlib import Path

import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DANDI = "https://api.dandiarchive.org/api/dandisets/000289/versions/0.240801.1040/assets/"
FIGSHARE = "https://ndownloader.figshare.com/files/"


def client():
    session = requests.Session()
    retries = Retry(total=4, backoff_factor=0.75, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


class RemoteFile(io.RawIOBase):
    """Seekable HTTPS file with bounded range requests for zipfile and h5py."""

    def __init__(self, session, url, size, chunk_size):
        self.session = session
        self.url = url
        self.size = size
        self.chunk_size = chunk_size
        self.position = 0
        self.cache = {}

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = [0, self.position, self.size][whence] + offset
        return self.position

    def readinto(self, target):
        start = self.position
        stop = min(self.size, start + len(target))
        if stop <= start:
            return 0
        for offset, block in self.cache.items():
            if offset <= start and stop <= offset + len(block):
                target[: stop - start] = block[start - offset : stop - offset]
                self.position = stop
                return stop - start
        low = max(0, start - 128 * 1024)
        high = min(self.size, max(stop + 65536, low + self.chunk_size))
        if high - low > 16 * 1024**2:
            raise ValueError("Unexpectedly large request for tabular data")
        interval = f"{low}-{high - 1}"
        with self.session.get(
            self.url, headers={"Range": f"bytes={interval}"}, timeout=(15, 70), stream=True
        ) as reply:
            reply.raise_for_status()
            if (
                reply.status_code != 206
                or reply.headers.get("Content-Range") != f"bytes {interval}/{self.size}"
            ):
                raise ValueError(f"Unexpected range response for {self.url}")
            block = reply.content
        if len(block) != high - low:
            raise OSError("Short range response")
        if len(self.cache) >= 8:
            del self.cache[next(iter(self.cache))]
        self.cache[low] = block
        return self.readinto(target)


def download_mat(session, target, url, expected):
    new = not target.exists()
    path = target.with_suffix(".part") if new else target
    if new:
        with session.get(url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with path.open("wb") as file:
                for block in response.iter_content(1024**2):
                    file.write(block)
    # Compare with the published file checksum.
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "md5").hexdigest()
    if checksum != expected:
        raise ValueError(f"Unexpected MAT contents in {path}")
    if new:
        path.replace(target)


def noorman(session, root):
    download_mat(
        session, root / "Noorman2024.mat", FIGSHARE + "47507636", "bd38869687de1198d480c14b6b686890"
    )


def contrast_arrays(file):
    assert b"varying contrast" in file["session_description"][()]
    position = file["processing/behavior/Position/SpatialSeries"]
    neurons = file["processing/ophys/Fluorescence/RoiResponseSeries"]
    trials = file["intervals/trials"]
    assert position["data"].attrs["unit"] == "radians"
    assert "1 = zero contrast" in trials["cue_contrast"].attrs["description"]
    np.testing.assert_allclose(position["timestamps"][()], neurons["timestamps"][()])
    np.testing.assert_array_equal(np.arange(neurons["data"].shape[1]), neurons["rois"][()])
    return {
        "time": position["timestamps"][()],
        "position": position["data"][()],
        "intensity": neurons["data"][()],
        "start": trials["start_time"][()],
        "end": trials["stop_time"][()],
        "cue": trials["cue_contrast"][()],
    }


def basnak(session, root):
    download_mat(
        session,
        root / "epg_basnak_author1.mat",
        "https://zenodo.org/api/records/15733533/files/file1.mat/content",
        "d90260b73dead4f4846b65983b057d22",
    )
    folder = root / "epg_basnak"
    folder.mkdir(exist_ok=True)
    metadata = session.get(DANDI, params={"page_size": 1000}, timeout=(15, 60))
    metadata.raise_for_status()
    listing = metadata.json()
    assert listing["next"] is None
    assets = {int(a["path"].split("/")[0][4:]): a for a in listing["results"]}
    for i in range(1, 16):
        item = assets[i]
        path = folder / f"{i:02}.npz"
        if not path.exists():
            uid = item["blob"]
            url = f"https://dandiarchive.s3.amazonaws.com/blobs/{uid[:3]}/{uid[3:6]}/{uid}"
            with (
                RemoteFile(session, url, item["size"], 512 * 1024) as fp,
                h5py.File(fp, "r") as file,
            ):
                arrays = contrast_arrays(file)
            temp = path.with_suffix(".part.npz")
            np.savez_compressed(temp, **arrays, asset=item["asset_id"], subject=i)
            temp.replace(path)
        with np.load(path) as data:
            assert data["asset"].item() == item["asset_id"] and data["subject"].item() == i
            assert len(data["time"]) == len(data["position"]) == len(data["intensity"])
            assert set(data["cue"]) == {1, 2, 3}


def extract(archive, entry, target):
    if target.exists():
        if target.stat().st_size != entry.file_size or zlib.crc32(target.read_bytes()) != entry.CRC:
            raise ValueError(f"Unexpected cached trial contents in {target}")
        return
    raw = archive.read(entry)
    temp = target.with_suffix(".part")
    temp.write_bytes(raw)
    temp.replace(target)


def turner_evans(session, root):
    for file_id, size, folder_name in [
        (23168198, 1160328456, "fly_epg_check"),
        (23201351, 1717584322, "epg_shi"),
    ]:
        folder = root / folder_name
        folder.mkdir(exist_ok=True)
        with (
            RemoteFile(session, FIGSHARE + str(file_id), size, 8 * 1024**2) as fp,
            zipfile.ZipFile(fp) as archive,
        ):
            if folder_name == "fly_epg_check":
                names = sorted(
                    n
                    for n in archive.namelist()
                    if n.startswith("TwoColor/") and re.search(r"_Dark_\d+[.]mat$", n)
                )
                assert len(names) == 50
                for i, name in enumerate(names):
                    extract(archive, archive.getinfo(name), folder / f"{i:02}.mat")
                manifest = folder / "files.txt"
                if manifest.exists():
                    assert manifest.read_text().splitlines() == names
                else:
                    manifest.write_text("\n".join(names) + "\n")
            else:
                entries = [
                    a
                    for a in archive.infolist()
                    if a.filename.startswith(("Shi/Delta7", "Shi/TuBu"))
                    and re.search(r"_\d+[.]mat$", a.filename)
                ]
                assert len(entries) == 188
                for entry in sorted(entries, key=lambda x: x.header_offset):
                    extract(archive, entry, folder / entry.filename.replace("/", "__"))


def main(root):
    root.mkdir(parents=True, exist_ok=True)
    with client() as session:
        for fetch in [noorman, basnak, turner_evans]:
            fetch(session, root)
            print(fetch.__name__, "verified", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
