"""Download pinned public inputs; resume incomplete transfers on the next run."""
import hashlib
import json
import subprocess
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ARC_REV = "210d026faf9955653af8916fad021475a3f00453"
MODEL = ROOT / "inputs" / "Qwen3-1.7B"
ARC = ROOT / "inputs" / "ARC-Easy"


def fetch(job):
    url, dest, entry = job
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    size = entry["size"]
    if dest.exists() and dest.stat().st_size == size:
        return
    if size > 1_000_000_000:
        chunk_size = 24 * 1024**2
        pieces = dest.parent / (dest.name + ".chunks")
        pieces.mkdir(exist_ok=True)
        def get_range(start):
            end = min(start + chunk_size, size) - 1
            piece = pieces / str(start)
            if piece.exists() and piece.stat().st_size == end - start + 1:
                return piece
            subprocess.run(["curl", "-fsSL", "--retry", "4", "--max-time", "180",
                            "-r", f"{start}-{end}", "-o", str(piece),
                            url + "?download=true"], check=True)
            if piece.stat().st_size != end - start + 1:
                raise ValueError(f"Bad range at {start}")
            return piece
        with ThreadPoolExecutor(max_workers=12) as pool:
            chunks = list(pool.map(get_range, range(0, size, chunk_size)))
        with part.open("wb") as target:
            for chunk in chunks:
                with chunk.open("rb") as source:
                    shutil.copyfileobj(source, target)
        shutil.rmtree(pieces)
    else:
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "4", "--connect-timeout", "15", "--speed-limit", "1024",
                        "--speed-time", "90", "--continue-at", "-", "--output", str(part),
                        url + "?download=true"], check=True)
    if part.stat().st_size != size:
        raise ValueError(f"Incomplete transfer: {dest}")
    if entry.get("lfs"):
        with part.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != entry["lfs"]["sha256"]:
            part.unlink()
            raise ValueError(f"Hash mismatch: {dest}. Rerun to retry.")
    part.replace(dest)
    print("Ready:", dest.name, flush=True)


def jobs(repo, rev, kind, folder):
    prefix = "datasets/" if kind == "datasets" else ""
    manifest = json.loads(subprocess.check_output([
        "curl", "-fsSL", "--retry", "3",
        f"https://huggingface.co/api/{kind}/{repo}/revision/{rev}?blobs=true"]))
    result = []
    for item in manifest["siblings"]:
        name = item["rfilename"]
        if kind == "datasets" and not name.startswith("ARC-Easy/"):
            continue
        if name == ".gitattributes":
            continue
        result.append((f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{name}",
                       folder / Path(name).name, item))
    return result


if __name__ == "__main__":
    files = jobs("allenai/ai2_arc", ARC_REV, "datasets", ARC)
    files += jobs("Qwen/Qwen3-1.7B", MODEL_REV, "models", MODEL)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, files))
