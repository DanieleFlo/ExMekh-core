"""Inspect, download and verify the pinned artifacts used by managed Core."""

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 4 * 2**20
_FICLONE = 0x40049409


class Problem(Exception):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class Artifact:
    path: str
    url: str
    size: int
    digest: str
    reuse_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArtifactState:
    present: bool
    installed: bool
    missing_bytes: int
    reusable: bool = False
    copy_bytes: int = 0

    @property
    def can_import(self):
        return self.present or self.reusable

    @property
    def disk_bytes(self):
        return self.missing_bytes + self.copy_bytes


def _fsync_dir(directory):
    if os.name == "posix":
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _fsync_dir(path.parent)


class PinnedStore:
    def __init__(self, root, token=None, *, local_receipts=None):
        """Verify existing bundles in place when local_receipts is supplied."""
        self.root = root.resolve()
        self._local_only = local_receipts is not None
        self._receipt_root = local_receipts.resolve() if self._local_only else self.root
        self._receipt_root.mkdir(parents=True, exist_ok=True)
        self._token = token
        self._reflink_supported = None

    def _resolve_member(self, relative_path, root):
        path = root / relative_path
        if not path.resolve().is_relative_to(root):
            raise Problem(
                "ARTIFACT_PATH", "The artifact path is outside the model directory."
            )
        return path

    def _path(self, artifact, suffix=""):
        root = (
            self._receipt_root if suffix in {".lock", ".verified.json"} else self.root
        )
        return self._resolve_member(artifact.path + suffix, root)

    def _reuse_candidates(self, artifact):
        if self._local_only:
            return
        for candidate_name in artifact.reuse_paths:
            if candidate_name == artifact.path:
                continue
            try:
                candidate = self._resolve_member(candidate_name, self.root)
            except Problem:
                continue
            metadata = self._regular_file(candidate, follow_symlinks=False)
            if metadata is not None and metadata.st_size == artifact.size:
                yield candidate

    def has_complete_file(self, artifact):
        try:
            metadata = self._regular_file(self._path(artifact))
            return metadata is not None and metadata.st_size == artifact.size
        except (OSError, Problem):
            return False

    def discard_partial(self, artifact):
        self._require_writable()
        with self._claim(artifact):
            for suffix in (".part", ".reuse.tmp"):
                self._path(artifact, suffix).unlink(missing_ok=True)

    @staticmethod
    def _fingerprint(metadata):
        return [
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
        ]

    def _verified_receipt(self, artifact, metadata):
        if metadata is None or metadata.st_size != artifact.size:
            return None
        try:
            receipt = json.loads(self._path(artifact, ".verified.json").read_text())
        except (OSError, ValueError, Problem):
            return None
        expected = [artifact.digest, self._fingerprint(metadata)]
        return receipt if receipt == expected else None

    def verification_receipts(self, artifacts):
        """Return verification records for the current files, keyed by bundle path."""
        receipts = {}
        for artifact in artifacts:
            try:
                metadata = self._regular_file(self._path(artifact))
            except (OSError, Problem):
                continue
            if receipt := self._verified_receipt(artifact, metadata):
                receipts[artifact.path] = receipt
        return receipts

    @staticmethod
    def _regular_file(path, *, follow_symlinks=True):
        try:
            metadata = path.stat() if follow_symlinks else path.lstat()
        except FileNotFoundError:
            return None
        return metadata if stat.S_ISREG(metadata.st_mode) else None

    def _supports_reflink(self):
        if self._reflink_supported is not None:
            return self._reflink_supported
        if self._local_only:
            self._reflink_supported = False
            return False
        supported = False
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with (
                tempfile.NamedTemporaryFile(
                    dir=self.root, prefix=".reflink-probe."
                ) as src,
                tempfile.NamedTemporaryFile(
                    dir=self.root, prefix=".reflink-probe."
                ) as dst,
            ):
                src.write(b"\0" * 4096)
                src.flush()
                supported = self._try_ficlone(src.fileno(), dst.fileno())
        except OSError:
            supported = False
        self._reflink_supported = supported
        return supported

    def inspect(self, artifact):
        metadata = self._regular_file(self._path(artifact))
        if metadata is not None and metadata.st_size == artifact.size:
            return ArtifactState(True, self._verified_receipt(artifact, metadata) is not None, 0)
        if metadata is None and next(self._reuse_candidates(artifact), None) is not None:
            copy_bytes = 0 if self._supports_reflink() else artifact.size
            return ArtifactState(False, False, 0, reusable=True, copy_bytes=copy_bytes)
        partial = (
            None
            if self._local_only
            else self._regular_file(self._path(artifact, ".part"))
        )
        downloaded = min(partial.st_size, artifact.size) if partial else 0
        return ArtifactState(metadata is not None, False, artifact.size - downloaded)

    def installed(self, artifact):
        try:
            return self.inspect(artifact).installed
        except (OSError, Problem):
            return False

    def remaining(self, artifact):
        return self.inspect(artifact).missing_bytes

    def _verify(self, path, artifact, report, check):
        digest = hashlib.sha256()
        processed = 0
        with path.open("rb") as stream:
            before = self._fingerprint(os.fstat(stream.fileno()))
            if before[2] != artifact.size:
                return None
            while data := stream.read(CHUNK):
                check()
                digest.update(data)
                processed += len(data)
                report("verifying", processed, artifact.size)
            after = self._fingerprint(os.fstat(stream.fileno()))
        return (
            before
            if before == after and digest.hexdigest() == artifact.digest
            else None
        )

    @contextlib.contextmanager
    def _claim(self, artifact):
        lock = self._path(artifact, ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Problem(
                    "ARTIFACT_BUSY",
                    "Another Core instance is preparing this file.",
                    409,
                ) from exc
            yield

    def ensure(self, artifact, report, check, *, import_only=False):
        with self._claim(artifact):
            return self._ensure_claimed(
                artifact, report, check, import_only or self._local_only
            )

    def _ensure_claimed(self, artifact, report, check, import_only):
        path = self._path(artifact)
        if self.installed(artifact):
            return path
        receipt = self._path(artifact, ".verified.json")
        if self._regular_file(path) is not None:
            fingerprint = self._verify(path, artifact, report, check)
            if fingerprint is None:
                raise Problem(
                    "CHECKSUM_MISMATCH",
                    "The existing file failed verification. Remove it and download again.",
                )
        else:
            fingerprint, reuse_mismatch = self._try_reuse(artifact, path, report, check)
            if fingerprint is None:
                if import_only:
                    if reuse_mismatch:
                        raise Problem(
                            "CHECKSUM_MISMATCH",
                            "The existing reusable file failed verification. Remove it and download again.",
                        )
                    raise Problem(
                        "ARTIFACT_MISSING",
                        "Place the expected file in the server model directory and retry.",
                    )
                fingerprint = self._download_and_commit(artifact, path, report, check)
        self._require_unchanged(path, fingerprint)
        atomic_json(receipt, [artifact.digest, fingerprint])
        return path

    def _commit_verified(self, staging, path, fingerprint, check):
        check()
        self._require_unchanged(staging, fingerprint)
        staging.replace(path)
        _fsync_dir(path.parent)
        # Renaming can change ctime while leaving the verified bytes intact.
        return self._require_unchanged(path, fingerprint, renamed=True)

    def _download_and_commit(self, artifact, path, report, check):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = self._path(artifact, ".part")
        partial_meta = self._regular_file(partial)
        offset = partial_meta.st_size if partial_meta is not None else 0
        if offset > artifact.size:
            raise Problem(
                "CHECKSUM_MISMATCH", "The partial file exceeds the expected size."
            )
        if offset < artifact.size:
            self._download(artifact, partial, offset, report, check)
        fingerprint = self._verify(partial, artifact, report, check)
        if fingerprint is None:
            partial.unlink(missing_ok=True)
            raise Problem(
                "CHECKSUM_MISMATCH",
                "The downloaded file failed verification. Retry the download.",
            )
        return self._commit_verified(partial, path, fingerprint, check)

    def _try_reuse(self, artifact, path, report, check):
        """Materialize an independent regular copy from a verified byte-identical sibling."""
        mismatch = False
        for candidate in self._reuse_candidates(artifact):
            fingerprint, failed_checksum = self._materialize_reuse(
                candidate, artifact, path, report, check
            )
            if fingerprint is not None:
                return fingerprint, False
            mismatch = mismatch or failed_checksum
        return None, mismatch

    def _materialize_reuse(self, candidate, artifact, path, report, check):
        try:
            src_fd = os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return None, False
        staging = None
        try:
            src_meta = os.fstat(src_fd)
            if not stat.S_ISREG(src_meta.st_mode) or src_meta.st_size != artifact.size:
                return None, False
            path.parent.mkdir(parents=True, exist_ok=True)
            staging = self._path(artifact, ".reuse.tmp")
            staging.unlink(missing_ok=True)
            dst_fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                if self._try_ficlone(src_fd, dst_fd):
                    os.fsync(dst_fd)
                    os.close(dst_fd)
                    dst_fd = -1
                    fingerprint = self._verify(staging, artifact, report, check)
                else:
                    if shutil.disk_usage(self.root).free < artifact.size:
                        raise Problem(
                            "DISK_SPACE_REQUIRED",
                            "Free space on the model drive and retry.",
                        )
                    owned_dst, dst_fd = dst_fd, -1
                    fingerprint = self._copy_and_verify(
                        src_fd, owned_dst, artifact, report, check
                    )
            finally:
                if dst_fd >= 0:
                    os.close(dst_fd)
            if fingerprint is None:
                staging.unlink(missing_ok=True)
                return None, True
            committed = self._commit_verified(staging, path, fingerprint, check)
            self._path(artifact, ".part").unlink(missing_ok=True)
            return committed, False
        except BaseException:
            if staging is not None:
                staging.unlink(missing_ok=True)
            raise
        finally:
            os.close(src_fd)

    @staticmethod
    def _try_ficlone(src_fd, dst_fd):
        try:
            fcntl.ioctl(dst_fd, _FICLONE, src_fd)
            return True
        except OSError:
            return False

    def _copy_and_verify(self, src_fd, dst_fd, artifact, report, check):
        digest = hashlib.sha256()
        processed = 0
        with os.fdopen(dst_fd, "wb") as writer, os.fdopen(os.dup(src_fd), "rb") as reader:
            while data := reader.read(CHUNK):
                check()
                if processed + len(data) > artifact.size:
                    return None
                digest.update(data)
                writer.write(data)
                processed += len(data)
                report("verifying", processed, artifact.size)
            writer.flush()
            os.fsync(writer.fileno())
            fingerprint = self._fingerprint(os.fstat(writer.fileno()))
        return (
            fingerprint
            if processed == artifact.size and digest.hexdigest() == artifact.digest
            else None
        )

    def _require_unchanged(self, path, fingerprint, *, renamed=False):
        try:
            current = self._fingerprint(path.stat())
        except FileNotFoundError:
            current = []
        fields = 4 if renamed else len(fingerprint)
        if current[:fields] != fingerprint[:fields]:
            raise Problem(
                "ARTIFACT_CHANGED",
                "The file changed during verification. Verify it again.",
                409,
            )
        return current

    def _download(self, artifact, partial, offset, report, check):
        if shutil.disk_usage(self.root).free < artifact.size - offset:
            raise Problem(
                "DISK_SPACE_REQUIRED", "Free space on the model drive and retry."
            )
        headers = {"Accept-Encoding": "identity", "User-Agent": "ExMekh-Core/1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        if self._token:
            headers["Authorization"] = "Bearer " + self._token
        request = urllib.request.Request(artifact.url, headers=headers)
        report("downloading", offset, artifact.size)
        started = time.monotonic()
        processed = offset
        try:
            response = urllib.request.build_opener(SafeRedirect()).open(
                request, timeout=20
            )
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise Problem(
                    "DOWNLOAD_ACCESS",
                    "Grant access to this model on Hugging Face and configure HF_TOKEN.",
                ) from exc
            raise Problem(
                "DOWNLOAD_HTTP", f"The model source responded with HTTP {exc.code}."
            ) from exc
        with response:
            expected_range = f"bytes {offset}-{artifact.size - 1}/{artifact.size}"
            if offset and (
                response.status != 206
                or response.headers.get("Content-Range") != expected_range
            ):
                raise Problem(
                    "RESUME_UNAVAILABLE",
                    "The source cannot resume this partial file. Discard the partial download to restart.",
                )
            if not offset and response.status != 200:
                raise Problem(
                    "DOWNLOAD_HTTP",
                    "The model source did not return a complete download.",
                )
            with partial.open("ab" if offset else "wb") as output:
                while data := response.read(CHUNK):
                    check()
                    if processed + len(data) > artifact.size:
                        raise Problem(
                            "DOWNLOAD_SIZE", "The source exceeded the manifest size."
                        )
                    output.write(data)
                    processed += len(data)
                    rate = (processed - offset) / max(time.monotonic() - started, 0.1)
                    report("downloading", processed, artifact.size, rate)
                output.flush()
                os.fsync(output.fileno())
        if processed != artifact.size:
            raise Problem(
                "DOWNLOAD_INCOMPLETE",
                "The connection ended before the file was complete. Resume the download.",
            )

    def remove(self, artifact):
        self.remove_all((artifact,))

    def remove_all(self, artifacts):
        self._require_writable()
        artifacts = tuple(artifacts)
        with contextlib.ExitStack() as locks:
            for artifact in artifacts:
                locks.enter_context(self._claim(artifact))
            for artifact in artifacts:
                for suffix in ("", ".part", ".reuse.tmp", ".verified.json"):
                    self._path(artifact, suffix).unlink(missing_ok=True)

    def _require_writable(self):
        if self._local_only:
            raise Problem(
                "ARTIFACT_READ_ONLY",
                "The existing suite directory is read-only to Core.",
            )


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new and new.host != req.host:
            new.remove_header("Authorization")
        if new and new.type != "https":
            raise Problem(
                "DOWNLOAD_REDIRECT", "The source redirected to an insecure address."
            )
        return new
