"""Run pip with retrying, length-checked downloads; retain pip hash checks.

The proxy has returned truncated bodies without a transport error. This
in-process downloader retries such responses and preserves verified files.
It does not modify pip's installed source or disable dependency/hash checks.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request
import urllib.parse

from pip._internal.network.download import BatchDownloader, Downloader
from pip._internal.network.session import PipSession
from pip._vendor.requests.models import Response
from pip._vendor.requests.structures import CaseInsensitiveDict


CACHE = Path(os.environ.get("CLASSIFICATION_DOWNLOAD_CACHE", r"D:\CodexEnvs\cache\verified-packages"))
CACHE.mkdir(parents=True, exist_ok=True)
ORIGINAL_GET = PipSession.get


def complete_index_get(self, url, **kwargs):
    """Retry incomplete public package-index responses before pip parses them."""
    host = urllib.parse.urlsplit(url).hostname
    if host not in {"pypi.org", "download.pytorch.org", "download-r2.pytorch.org"}:
        return ORIGINAL_GET(self, url, **kwargs)
    headers = dict(self.headers)
    headers.update(kwargs.get("headers") or {})
    headers["Accept-Encoding"] = "identity"
    for attempt in range(12):
        try:
            separator = "&" if "?" in url else "?"
            fresh_url = url + separator + "classification_index_retry={}&request={}".format(attempt, time.time_ns())
            request = urllib.request.Request(fresh_url, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as incoming:
                data = incoming.read()
                expected_size = int(incoming.headers.get("Content-Length", "0"))
                if expected_size and len(data) != expected_size:
                    raise RuntimeError("Truncated package index")
                if "json" in incoming.headers.get("Content-Type", ""):
                    json.loads(data)
                response = Response()
                response.status_code = incoming.status
                response.headers = CaseInsensitiveDict(dict(incoming.headers))
                response._content = data
                response._content_consumed = True
                response.url = url
                response.encoding = "utf-8"
                return response
        except Exception as error:
            print("Index retry {}/12 for {}: {}".format(attempt + 1, host, error), flush=True)
            if attempt == 11:
                raise
            time.sleep(min(2 ** attempt, 10))


def file_hash(path, algorithm="sha256"):
    hasher = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            hasher.update(block)
    return hasher.hexdigest()


def verified_download(self, link, location):
    filename = Path(link.filename).name
    url = link.url_without_fragment
    expected_hash = link.hash
    algorithm = link.hash_name or "sha256"
    cached = CACHE / filename
    info_path = cached.with_name(filename + ".json")
    if cached.exists() and info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("url") == url and expected_hash and file_hash(cached, algorithm) == expected_hash:
            destination = Path(location) / filename
            shutil.copyfile(cached, destination)
            print("Using verified download: " + filename, flush=True)
            return str(destination), info.get("content_type", "application/octet-stream")
    for attempt in range(12):
        temporary = cached.with_name(filename + ".downloading")
        try:
            separator = "&" if "?" in url else "?"
            fresh_url = url + separator + "classification_retry={}&request={}".format(attempt, time.time_ns())
            request = urllib.request.Request(fresh_url, headers={"Accept-Encoding": "identity"})
            hasher = hashlib.new(algorithm)
            count = 0
            with urllib.request.urlopen(request, timeout=90) as response:
                content_type = response.headers.get("Content-Type", "application/octet-stream")
                expected_size = int(response.headers.get("Content-Length", "0"))
                with temporary.open("wb") as target:
                    while block := response.read(1024 * 1024):
                        target.write(block)
                        hasher.update(block)
                        count += len(block)
            if expected_size and count != expected_size:
                raise RuntimeError("Truncated {}: {} / {}".format(filename, count, expected_size))
            if expected_hash and hasher.hexdigest() != expected_hash:
                raise RuntimeError("Publisher hash mismatch for " + filename)
            temporary.replace(cached)
            info_path.write_text(json.dumps({"url": url, "content_type": content_type,
                "size": count, "hash_algorithm": algorithm, "hash": hasher.hexdigest()}, indent=2), encoding="utf-8")
            destination = Path(location) / filename
            shutil.copyfile(cached, destination)
            print("Verified download: {} ({:.1f} MiB)".format(filename, count / 1048576), flush=True)
            return str(destination), content_type
        except Exception as error:
            print("Download retry {}/12 for {}: {}".format(attempt + 1, filename, error), flush=True)
            if attempt == 11:
                raise
            time.sleep(min(2 ** attempt, 10))


def verified_batch_download(self, links, location):
    for link in links:
        yield link, verified_download(self, link, location)


Downloader.__call__ = verified_download
BatchDownloader.__call__ = verified_batch_download
PipSession.get = complete_index_get

if __name__ == "__main__":
    from pip._internal.cli.main import main
    raise SystemExit(main(sys.argv[1:]))
