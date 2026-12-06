"""Local HTTP fixtures verify resume/integrity without downloading FMA."""

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from threading import Thread
import zipfile

import pytest

from music_popularity.fma.data.download import download_archive


def zip_bytes(name="fma_test/test.txt", content=b"test music metadata"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, content)
    return buffer.getvalue()


@contextmanager
def server(payload, use_ranges=True, invalid_range=False):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested = self.headers.get("Range")
            requests.append(requested)
            start = int(requested.removeprefix("bytes=").removesuffix("-")) if requested and use_ranges else 0
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(payload) - start))
            self.send_header("ETag", '"fixture-v1"')
            if start:
                actual_start = start + 1 if invalid_range else start
                self.send_header("Content-Range", f"bytes {actual_start}-{len(payload)-1}/{len(payload)}")
            self.end_headers()
            self.wfile.write(payload[start:])
        def log_message(self, *args):
            pass
    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{http.server_port}/fixture.zip", requests
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


def spec_for(url, payload):
    return {"filename": "fixture.zip", "root": "fma_test", "url": url,
            "sha1": hashlib.sha1(payload).hexdigest()}


def partial(tmp_path, spec, payload):
    (tmp_path / "fixture.zip.part").write_bytes(payload[:20])
    (tmp_path / "fixture.zip.download.json").write_text(json.dumps({
        "schema_version": 1, "url": spec["url"], "expected_sha1": spec["sha1"],
        "total_bytes": len(payload), "etag": '"fixture-v1"'}))


@pytest.mark.parametrize("use_ranges", [True, False])
def test_resume_or_restart_then_verified_extract(tmp_path, use_ranges):
    payload = zip_bytes()
    with server(payload, use_ranges=use_ranges) as (url, requests):
        spec = spec_for(url, payload)
        partial(tmp_path, spec, payload)
        result = download_archive(spec, tmp_path, retries=0)
    assert requests == ["bytes=20-"]
    assert result["sha256"] == hashlib.sha256(payload).hexdigest()
    assert result["status"] == "complete"
    assert (tmp_path / "fma_test/test.txt").read_bytes() == b"test music metadata"
    assert (tmp_path / "fixture.zip.complete.json").exists()
    assert not (tmp_path / "fixture.zip.part").exists()


def test_malformed_range_never_appends(tmp_path):
    payload = zip_bytes()
    with server(payload, invalid_range=True) as (url, _):
        spec = spec_for(url, payload)
        partial(tmp_path, spec, payload)
        with pytest.raises(ValueError, match="Content-Range"):
            download_archive(spec, tmp_path, retries=0)
    assert (tmp_path / "fixture.zip.part").read_bytes() == payload[:20]


def test_corrupt_download_cannot_extract(tmp_path):
    payload = zip_bytes()
    with server(payload) as (url, _):
        spec = {**spec_for(url, payload), "sha1": "0" * 40}
        with pytest.raises(ValueError, match="SHA-1"):
            download_archive(spec, tmp_path, retries=0)
    assert not (tmp_path / "fma_test").exists()
    assert (tmp_path / "fixture.zip.part").exists()


def test_zip_traversal_rejected(tmp_path):
    payload = zip_bytes("fma_test/../../outside.txt")
    (tmp_path / "fixture.zip").write_bytes(payload)
    with pytest.raises(ValueError, match="Unsafe archive member"):
        download_archive(spec_for("unused", payload), tmp_path)
    assert not (tmp_path.parent / "outside.txt").exists()


def test_resume_extraction_preserves_user_changes(tmp_path):
    payload = zip_bytes()
    (tmp_path / "fixture.zip").write_bytes(payload)
    directory = tmp_path / "fma_test"
    directory.mkdir()
    (directory / "test.txt").write_text("user edit")
    with pytest.raises(FileExistsError, match="preserving user data"):
        download_archive(spec_for("unused", payload), tmp_path)
    assert (directory / "test.txt").read_text() == "user edit"
    assert not (tmp_path / "fixture.zip.complete.json").exists()
