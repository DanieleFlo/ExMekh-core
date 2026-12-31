"""Run the frozen final protocol with read-only cold-start diagnostics."""

import gc
import shutil
from pathlib import Path

import torch
from breve120 import setup
from routing120 import dual
from routing120 import run as r
from routing120.metrics import BANDS, PANEL_KS
from routing120.models import Forecaster
from routing120.train import atomic, digest, read, restore, status

import cold_plots
from cold_start import LENGTHS, MATCHED, Prefixes


class Diagnostics:
    def __init__(self, data, final, identity):
        self.data, self.final, self.identity = data, final, identity
        self.root = final / "cold_start"
        self.cache = None
        lock = Path(__file__).with_name("cold_start.lock.json")
        protocol = {
            "diagnostic_only": True,
            "selection": identity["selection"],
            "manifest": identity["manifest"],
            "plan": identity["plan"],
            "code": read(lock),
            "classic": r.NAME,
            "ks": list(PANEL_KS),
            "bands": [list(b) for b in BANDS],
            "natural": list(LENGTHS),
            "matched_at_20": list(MATCHED),
            "current_included": True,
            "mtp_depth_cap": 4,
            "per_epoch": "one balanced prefix per validation response, fixed shuffle",
            "seed": data.seed,
        }
        dual.freeze(self.root / "protocol.json", protocol)
        self.sha = digest(self.root / "protocol.json")

    def cohort(self, split):
        if split == "test" and not all(
            (self.final / p).is_file()
            for p in ("decision.json", "test-report.json", "finished.json")
        ):
            raise ValueError("Holdout locked")
        if self.cache is None or self.cache.split != split:
            self.cache = None
            self.cache = Prefixes(self.data, split)
            dual.freeze(
                self.root / (split + "-cohort.json"),
                {"keys": self.cache.keys, "panel": self.cache.mixed if split == "val" else None},
            )
        return self.cache

    def record(self, folder, c, epoch=None):
        last = folder / "last.pt"
        if not last.exists():
            if epoch is None:
                return False
            raise FileNotFoundError(last)
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["meta"] != {"config": c, "identity": self.identity, "size": self.data.size} or (
            epoch is not None and ck["epoch"] != epoch
        ):
            raise ValueError("Invalid training checkpoint")
        epoch = ck["epoch"]
        row = r.summary(
            {
                "config": c,
                "folder": str(folder),
                "history": ck["history"],
                "parameters": 0,
                "origins": self.data.size["train"],
            }
        )
        dest = self.root / folder.name
        path = dest / f"epoch-{epoch:03d}.json"
        meta = {"epoch": epoch, "protocol": self.sha, "sha256": digest(last)}
        if not path.exists():
            with torch.random.fork_rng(
                devices=[] if self.data.device.type == "cpu" else [self.data.device]
            ):
                model = Forecaster(c)
                model.load_state_dict(ck["model"])
                values = self.cohort("val").evaluate(model.to(self.data.device), c)
                row["parameters"] = sum(p.numel() for p in model.parameters())
            atomic(path, {"meta": meta, "row": row, "values": values})
        cur = read(path)
        if cur["meta"] != meta:
            raise ValueError("Stale cold panel")
        records = []
        for i in range(1, epoch + 1):
            saved = read(dest / f"epoch-{i:03d}.json")
            records.append(dict(epoch=i, **cold_plots.fields(saved["values"])))
        cold_plots.progress(dest, cur["row"], records)
        print(
            "COLD val",
            folder.name,
            epoch,
            "R32 net/classic",
            records[-1]["net_r32_1_120"],
            records[-1]["classic_r32_1_120"],
            flush=True,
        )
        return False

    def best(self, row, split):
        folder = Path(row["folder"])
        path = self.root / folder.name / f"best-{split}.json"
        sha = digest(folder / "best.pt")
        if sha != row.get("sha256", sha):
            raise ValueError("Checkpoint changed")
        meta = {"epoch": row["best_epoch"], "protocol": self.sha, "sha256": sha, "split": split}
        if not path.exists():
            cohort = self.cohort(split)
            model = restore(folder, self.data.device, row["best_epoch"], row["config"])
            values = cohort.sweep(model, row["config"])
            atomic(path, dict(meta=meta, row=row, **values))
        if read(path)["meta"] != meta:
            raise ValueError("Stale cold sweep")
        cold_plots.compare(self.root, split)


def main():
    from raccolta5m import DATA, ROOT

    torch.set_num_threads(6)
    torch.backends.mha.set_fastpath_enabled(False)
    out = r.OUTPUT
    if not Path("/mnt/d").is_mount() or shutil.disk_usage(out).free < 12 * 1024**3:
        raise OSError("Check D storage")
    plan, manifest, spec, _, _, b = setup(out, DATA / "manifest.json")
    decision = out / "comparison/selected.json"
    selected = read(decision)
    if len(selected) != 3 or {dual.family_name(w["config"]) for w in selected} != set(
        spec["families"]
    ):
        raise ValueError("Unexpected finalists")
    identity = dict(b, selection=digest(decision))
    status(ROOT, "prepare", phase="final")
    data = r.Corpus(DATA, manifest, None, plan["seed"], "cuda", plan["panel"])
    final = out / "final"
    diag = Diagnostics(data, final, identity)

    def final_fit(data, c, target, folder):
        def observe(epoch, score):
            # fit calls this only after committing last.pt. Never prune.
            return diag.record(folder, c, epoch)

        maximum = plan["micro"]
        while True:
            try:
                diag.record(folder, c)
                result = r.fit(data, c, target, folder, ROOT, identity, maximum, observe)
                break
            except torch.cuda.OutOfMemoryError:
                if maximum <= 1:
                    raise
                maximum //= 2
            gc.collect()
            torch.cuda.empty_cache()
        if len(result["history"]) != target:
            raise ValueError("Incomplete training")
        status(ROOT, "evaluate", name=folder.name, split="cold-val")
        diag.best(r.summary(result), "val")
        return result

    r.final(data, plan, final, selected, final_fit, ROOT)
    ranked = read(final / "ranking.json")
    for row in ranked:
        status(ROOT, "evaluate", name=Path(row["folder"]).name, split="cold-test")
        diag.best(row, "test")
    atomic(
        diag.root / "complete.json",
        {
            "decision": digest(final / "decision.json"),
            "results": {
                str(p.relative_to(diag.root)): digest(p)
                for p in sorted(diag.root.glob("*/best-*.json"))
            },
        },
    )


if __name__ == "__main__":
    main()
