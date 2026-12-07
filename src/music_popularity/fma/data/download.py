"""Resumable official FMA downloads with checksums and safe extraction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile
import zlib

from ..common import write_json


ARCHIVES = {
    "metadata": {"filename": "fma_metadata.zip", "url": "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip",
                 "sha1": "f0df49ffe5f2a6008d7dc83c6915b31835dfe733", "root": "fma_metadata"},
    "medium": {"filename": "fma_medium.zip", "url": "https://os.unil.cloud.switch.ch/fma/fma_medium.zip",
               "sha1": "c67b69ea232021025fca9231fc1c7c1a063ab50b", "root": "fma_medium"},
}
CHUNK_SIZE = 1024 * 1024
RESERVE_BYTES = 256 * 1024 * 1024


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    os.replace(temporary, path)


def _hashes(path):
    sha1, sha256 = hashlib.sha1(), hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK_SIZE), b""):
            sha1.update(block)
            sha256.update(block)
    return {"sha1": sha1.hexdigest(), "sha256": sha256.hexdigest(), "bytes": path.stat().st_size}


def _require_space(directory, required):
    free = shutil.disk_usage(directory).free
    if required + RESERVE_BYTES > free:
        raise OSError(f"Insufficient disk space: need {required + RESERVE_BYTES:,} bytes, free {free:,}")


def _stream(spec, destination, retries=5, timeout=45, progress_interval=30):
    """Resume only a downloader-owned .part; validate Content-Range before append."""
    archive = destination / spec["filename"]
    partial = destination / (spec["filename"] + ".part")
    state_file = destination / (spec["filename"] + ".download.json")
    owner = {"schema_version": 1, "url": spec["url"], "expected_sha1": spec["sha1"]}
    if partial.exists():
        if not state_file.exists():
            raise ValueError(f"Unrecognized partial file; preserve and inspect it before retrying: {partial}")
        state = _read_json(state_file)
        if any(state.get(key) != value for key, value in owner.items()):
            raise ValueError(f"Partial download provenance does not match: {partial}")
    else:
        state = dict(owner)
        _atomic_json(state_file, state)
    last_progress = 0.0
    for attempt in range(retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "music-popularity-fma/1", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            validator = state.get("etag") or state.get("last_modified")
            if validator:
                headers["If-Range"] = validator
        try:
            try:
                response = urlopen(Request(spec["url"], headers=headers), timeout=timeout)
            except HTTPError as error:
                if error.code == 416 and offset and state.get("total_bytes") == offset:
                    break  # A previous read completed before its process was interrupted.
                raise
            with response:
                status = response.status
                if status not in {200, 206}:
                    raise ValueError(f"Unexpected HTTP status {status}")
                content_length = response.headers.get("Content-Length")
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or int(match[2]) < offset:
                        raise ValueError("Invalid Content-Range; refusing to append mismatched bytes")
                    total = int(match[3])
                    expected_response = int(match[2]) - offset + 1
                    if int(match[2]) >= total or (content_length and int(content_length) != expected_response):
                        raise ValueError("Inconsistent Content-Range/Content-Length")
                    if state.get("total_bytes") not in (None, total):
                        raise ValueError("Remote archive length changed during resume")
                    new_etag = response.headers.get("ETag")
                    if state.get("etag") and new_etag and state["etag"] != new_etag:
                        raise ValueError("Remote ETag changed during partial response")
                    mode = "ab" if offset else "wb"
                else:
                    # Server ignored Range or If-Range detected a new version: restart our partial.
                    offset = 0
                    total = int(content_length) if content_length else None
                    mode = "wb"
                if total is not None:
                    _require_space(destination, max(0, total - offset))
                state.update(total_bytes=total, etag=response.headers.get("ETag"),
                             last_modified=response.headers.get("Last-Modified"))
                _atomic_json(state_file, state)
                received = offset
                with partial.open(mode) as target:
                    while True:
                        block = response.read(CHUNK_SIZE)
                        if not block:
                            break
                        target.write(block)
                        received += len(block)
                        now = time.monotonic()
                        if now - last_progress >= progress_interval:
                            suffix = f"/{total / 2**30:.2f} GiB ({100*received/total:.1f}%)" if total else " GiB"
                            print(f"{spec['filename']}: {received / 2**30:.2f}{suffix}", flush=True)
                            last_progress = now
                    target.flush()
                    os.fsync(target.fileno())
                if total is not None and received != total:
                    raise OSError(f"Incomplete response: {received}/{total} bytes")
                break
        except (URLError, HTTPException, TimeoutError, ConnectionError, OSError) as error:
            if attempt >= retries:
                raise OSError(f"Download paused after retries; .part can resume: {spec['filename']}: {error}") from error
            print(f"{spec['filename']}: retry {attempt + 1}/{retries}: {error}", flush=True)
            time.sleep(min(2 ** attempt, 10))
    hashes = _hashes(partial)
    if hashes["sha1"] != spec["sha1"]:
        raise ValueError(f"Official SHA-1 mismatch for {partial}; file preserved for inspection")
    if archive.exists():
        raise FileExistsError(f"Archive appeared while downloading: {archive}")
    partial.rename(archive)
    _atomic_json(state_file, {**state, **hashes, "status": "verified"})
    return archive, hashes


def _entry_path(destination, name, expected_root):
    relative = PurePosixPath(name)
    if (not relative.parts or relative.is_absolute() or ".." in relative.parts
            or "\\" in name or ":" in name or relative.parts[0] != expected_root):
        raise ValueError(f"Unsafe archive member: {name}")
    target = destination.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(destination.resolve()):
        raise ValueError(f"Archive member escapes destination: {name}")
    return target


def _matches_member(path, member):
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False
    crc = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK_SIZE), b""):
            crc = zlib.crc32(block, crc)
    return (crc & 0xffffffff) == member.CRC


def _extract(archive, spec, destination, hashes, progress_interval=30):
    marker = destination / (spec["filename"] + ".complete.json")
    if marker.exists():
        previous = _read_json(marker)
        if previous.get("sha256") != hashes["sha256"]:
            raise ValueError("Existing extraction marker belongs to a different archive")
        if not (destination / spec["root"]).is_dir():
            raise ValueError("Extraction marker exists but extracted directory is missing")
        return previous
    scratch = destination / ".fma-extract" / spec["filename"]
    scratch.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        targets, seen, remaining = [], set(), 0
        for member in members:
            target = _entry_path(destination, member.filename, spec["root"])
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Archive symlinks are not supported: {member.filename}")
            key = str(target.resolve()).casefold()
            if key in seen:
                raise ValueError(f"Duplicate/colliding archive path: {member.filename}")
            seen.add(key)
            if not member.is_dir():
                if target.exists():
                    if not _matches_member(target, member):
                        raise FileExistsError(f"Existing file differs; preserving user data: {target}")
                else:
                    remaining += member.file_size
            targets.append((member, target))
        _require_space(destination, remaining)
        last_progress = 0.0
        extracted = 0
        for member, target in targets:
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                continue  # Contents were verified by CRC and size above.
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = scratch / (hashlib.sha256(member.filename.encode()).hexdigest() + ".part")
            with source.open(member) as input_file, temporary.open("wb") as output_file:
                shutil.copyfileobj(input_file, output_file, CHUNK_SIZE)
            # ZipFile validates CRC while reading. Rename refuses to overwrite on Windows;
            # explicit existence check also preserves files created during extraction.
            if target.exists():
                raise FileExistsError(f"Destination appeared during extraction: {target}")
            temporary.rename(target)
            extracted += 1
            now = time.monotonic()
            if now - last_progress >= progress_interval:
                print(f"{spec['filename']}: extracting {extracted} files", flush=True)
                last_progress = now
    result = {"schema_version": 1, "url": spec["url"], **hashes, "status": "complete",
              "root": spec["root"], "file_count": sum(not m.is_dir() for m in members),
              "uncompressed_bytes": sum(m.file_size for m in members), "completed_unix": time.time()}
    _atomic_json(marker, result)
    return result


def download_archive(spec, destination, extract=True, retries=5, timeout=45, progress_interval=30):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / spec["filename"]
    if archive.exists():
        hashes = _hashes(archive)
        if hashes["sha1"] != spec["sha1"]:
            raise ValueError(f"Existing archive has wrong SHA-1; preserving it: {archive}")
    else:
        archive, hashes = _stream(spec, destination, retries, timeout, progress_interval)
    if extract:
        return _extract(archive, spec, destination, hashes, progress_interval)
    return {"status": "verified", "url": spec["url"], **hashes}


def download(destination="data/raw/fma", archives=("metadata", "medium"), extract=True, workers=2):
    names = list(archives)
    if not names or len(names) != len(set(names)) or set(names) - set(ARCHIVES):
        raise ValueError("archives must be a unique selection of metadata and medium")
    if workers < 1 or workers > 2:
        raise ValueError("Use one or two download workers")
    with ThreadPoolExecutor(max_workers=min(workers, len(names))) as executor:
        futures = {name: executor.submit(download_archive, ARCHIVES[name], destination, extract) for name in names}
        return {name: future.result() for name, future in futures.items()}
