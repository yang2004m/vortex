"""Resume HTTP range downloads, then enforce the publisher's SHA-256."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--chunk-mib", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        actual = digest(args.output)
        if actual == args.sha256:
            print("Existing wheel passed SHA-256", flush=True)
            return
        raise RuntimeError("Existing destination does not match the expected SHA-256")
    part_root = args.output.with_name(args.output.name + ".parts")
    part_root.mkdir(exist_ok=True)
    chunk_size = args.chunk_mib * 1024 * 1024
    part_count = (args.size + chunk_size - 1) // chunk_size
    metadata = {"url": args.url, "sha256": args.sha256, "size": args.size, "chunk_size": chunk_size}
    metadata_path = part_root / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise RuntimeError("Resume metadata does not match")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def fetch(index):
        start = index * chunk_size
        end = min(start + chunk_size, args.size) - 1
        expected_size = end - start + 1
        part = part_root / ("{:05d}.part".format(index))
        if part.exists() and part.stat().st_size == expected_size:
            return expected_size
        for attempt in range(12):
            try:
                separator = "&" if "?" in args.url else "?"
                url = args.url + separator + "codex_part={}&retry={}&request={}".format(index, attempt, time.time_ns())
                request = urllib.request.Request(url, headers={"Range": "bytes={}-{}".format(start, end), "Accept-Encoding": "identity"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    expected_range = "bytes {}-{}/{}".format(start, end, args.size)
                    if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                        raise RuntimeError("Unexpected range response: {} {}".format(response.status, response.headers.get("Content-Range")))
                    data = response.read()
                if len(data) != expected_size:
                    raise RuntimeError("Truncated part {}: {} / {}".format(index, len(data), expected_size))
                temporary = part.with_suffix(".downloading")
                temporary.write_bytes(data)
                temporary.replace(part)
                return expected_size
            except Exception:
                if attempt == 11:
                    raise
                time.sleep(min(2 ** attempt, 10))

    completed = 0
    last_report = 0.0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, index) for index in range(part_count)]
        for future in as_completed(futures):
            completed += future.result()
            now = time.monotonic()
            if now - last_report >= 15 or completed == args.size:
                print("Downloaded {:.1f}% ({:.1f}/{:.1f} MiB), elapsed {:.0f}s".format(100 * completed / args.size, completed / 1048576, args.size / 1048576, now - started), flush=True)
                last_report = now
    temporary_output = args.output.with_suffix(".verified-download")
    hasher = hashlib.sha256()
    with temporary_output.open("wb") as target:
        for index in range(part_count):
            with (part_root / ("{:05d}.part".format(index))).open("rb") as part:
                while data := part.read(1024 * 1024):
                    target.write(data)
                    hasher.update(data)
    actual = hasher.hexdigest()
    if temporary_output.stat().st_size != args.size or actual != args.sha256:
        raise RuntimeError("Full wheel verification failed: " + actual)
    temporary_output.replace(args.output)
    print("Full wheel passed publisher SHA-256: " + actual, flush=True)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            hasher.update(block)
    return hasher.hexdigest()


if __name__ == "__main__":
    main()
