"""Optional GPU check of the Qwen4 Mamba wire formats on one fixed input."""
import argparse
import hashlib
from pathlib import Path
import socket
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_mamba_gpu_worker import COUNTS, PREFIX_ROWS, PREFIX_TAG, TAG, Predictor, receive, score_request


def check(predictor, blocks, tag, *, cut=False):
    errors = []

    def serve(channel):
        with channel:
            try:
                score_request(channel, predictor, {})
            except EOFError:
                if not cut:
                    errors.append("early EOF")
            except Exception as exc:
                errors.append(str(exc))

    client, server = socket.socketpair()
    with client:
        client.settimeout(10)
        worker = threading.Thread(target=serve, args=(server,))
        worker.start()
        client.sendall(tag)
        for block in (blocks[:-1] if cut else blocks):
            client.sendall(block)
        client.shutdown(socket.SHUT_WR)
        if cut:
            assert client.recv(1) == b""
        else:
            assert receive(client, 8) == tag
            reuse = receive(client, 15 * 40 * 256 * 4)
            if tag == PREFIX_TAG:
                rows = receive(client, PREFIX_ROWS * 40 * 256 * 4)
                p = predictor.row_probabilities[:PREFIX_ROWS].detach().cpu().double().numpy()
                actual = np.frombuffer(rows, dtype=np.float32).reshape(p.shape)
                np.testing.assert_allclose(actual, 1 - (1 - p)**8, rtol=2e-6, atol=1e-7)
                print("per-position max absolute error", np.max(np.abs(actual - (1 - (1 - p)**8))))
            assert client.recv(1) == b""
    worker.join(timeout=10)
    assert not worker.is_alive() and not errors, errors
    return None if cut else reuse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    predictor = Predictor(args.checkpoint, "cuda:0")
    blocks = [bytearray(n) for n in COUNTS]
    blocks[0][:] = bytes(range(256)) * (COUNTS[0] // 256) + bytes(range(COUNTS[0] % 256))
    blocks[1][-80:] = bytes([1]) * 80
    blocks[2][-1] = 1
    np.frombuffer(blocks[3], dtype=np.float32)[-2048:] = np.linspace(-1, 1, 2048)
    base = check(predictor, blocks, TAG)
    check(predictor, blocks, PREFIX_TAG, cut=True)
    assert check(predictor, blocks, PREFIX_TAG) == base
    assert check(predictor, blocks, TAG) == base
    print("identical reuse payload", hashlib.sha256(base).hexdigest())
    times = {False: [], True: []}
    for i in range(32):
        for enabled in (bool(i % 2), not i % 2):
            start = time.monotonic()
            predictor.predict(blocks, prefix=enabled)
            times[enabled].append((time.monotonic() - start) * 1000)
    for enabled, values in times.items():
        print("prefix", enabled, "worker only p50/p95 ms", np.percentile(values, [50, 95]))
    print("GPU", torch.cuda.get_device_name())


if __name__ == "__main__":
    main()
