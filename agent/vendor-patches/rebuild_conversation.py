"""Reproduce the conversation overlay from the pinned DS4 wheel and source diff."""

import base64
import csv
import hashlib
import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

BASE = "79e5a917b845593434d3cc2efd1e85d4e4763f4d"
WHEEL = "agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl"
PATCH = Path(__file__).with_name("exmekh-lib-conversation.patch").resolve()


def checksum(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).decode().rstrip("=")


def rebuild(output: Path) -> None:
    original = subprocess.check_output(["git", "show", f"{BASE}:{WHEEL}"])
    with (
        tempfile.TemporaryDirectory() as work,
        zipfile.ZipFile(io.BytesIO(original)) as src,
    ):
        src.extractall(work)
        subprocess.run(["git", "apply", str(PATCH)], cwd=work, check=True)
        record = next(
            name for name in src.namelist() if name.endswith(".dist-info/RECORD")
        )
        rows = list(csv.reader(src.read(record).decode().splitlines()))
        files = {
            name: b"" if name.endswith("/") else (Path(work) / name).read_bytes()
            for name in src.namelist()
        }
        for row in rows:
            name = row[0]
            if name != record:
                row[1:] = [checksum(files[name]), str(len(files[name]))]
        data = io.StringIO()
        csv.writer(data, lineterminator="\n").writerows(rows)
        files[record] = data.getvalue().encode()
        with zipfile.ZipFile(output, "w") as dst:
            for info in src.infolist():
                dst.writestr(info, files[info.filename])
    with zipfile.ZipFile(output) as wheel:
        for name, digest, length in rows:
            if name != record:
                payload = wheel.read(name)
                if checksum(payload) != digest or str(len(payload)) != length:
                    raise ValueError(f"Bad RECORD entry for {name}")
    print(
        f"{len(rows) - 1} verified entries, SHA-256 {hashlib.sha256(output.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]))
