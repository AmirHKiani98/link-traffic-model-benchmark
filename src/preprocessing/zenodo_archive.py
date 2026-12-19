"""Read individual pNEUMA CSVs from the official Zenodo ZIP using HTTP ranges."""

import io
import os
import shutil
import zipfile
from pathlib import Path

import requests


RECORD_API = "https://zenodo.org/api/records/10491409"
ARCHIVE_NAME = "pNEUMA_dataset.zip"


class HTTPRangeReader(io.RawIOBase):
    """Seekable remote file with one cached block for ZIP metadata and members."""

    def __init__(self, url: str, size: int, block_size: int = 4 * 1024 * 1024):
        self.url = url
        self.size = size
        self.block_size = block_size
        self.position = 0
        self.block_start = -1
        self.block = b""
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        position = (offset if whence == os.SEEK_SET else
                    self.position + offset if whence == os.SEEK_CUR else
                    self.size + offset)
        if position < 0:
            raise ValueError("Cannot seek before start of ZIP archive")
        self.position = position
        return position

    def read(self, count=-1):
        if count < 0:
            count = self.size - self.position
        count = min(count, self.size - self.position)
        result = bytearray()
        while count > 0:
            start = (self.position // self.block_size) * self.block_size
            if start != self.block_start:
                end = min(start + self.block_size, self.size) - 1
                response = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=(10, 120),
                )
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != end - start + 1:
                    raise IOError("Zenodo archive does not support the requested byte range")
                self.block = response.content
                self.block_start = start
            offset = self.position - start
            chunk = self.block[offset:offset + count]
            result.extend(chunk)
            self.position += len(chunk)
            count -= len(chunk)
        return bytes(result)

    def close(self):
        self.session.close()
        super().close()


def download_csv_from_zenodo(location: str, date: str, time: str, destination: str | Path):
    """Extract one named trajectory CSV without downloading the entire archive."""
    response = requests.get(RECORD_API, timeout=20)
    response.raise_for_status()
    archive = next(file for file in response.json()["files"] if file["key"] == ARCHIVE_NAME)
    member = f"pNEUMA_dataset/{date}_{location}_{time}.csv"
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        with HTTPRangeReader(archive["links"]["self"], archive["size"]) as remote:
            with zipfile.ZipFile(remote) as zipped:
                if member not in zipped.namelist():
                    raise FileNotFoundError(f"Recording {member} is absent from Zenodo")
                with zipped.open(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return str(destination)
