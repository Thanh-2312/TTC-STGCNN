"""Download pinned public checkpoints and stage the ETH/UCY test files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("eth", "hotel", "univ", "zara1", "zara2")
RE_FILES = {
    "eth": ("reeth", "P8_haar_fixed_p101_epoch143.pt"),
    "hotel": ("rehotel", "a4_no-linear-base_no-self-bias_epoch234.pt"),
    "univ": ("reuniv13", "P8_haar_fixed_epoch108.pt"),
    "zara1": ("rezara1", "bias_test_epoch170.pt"),
    "zara2": ("rezara2", "P8_haar_fixed_epoch129.pt"),
}
RE_URL = "https://raw.githubusercontent.com/cocoon2wong/Project-Monandaeg/42d88ba95e45f441f72318d673c5effd5ef356ec"
MART_URL = "https://raw.githubusercontent.com/gist-ailab/MART/fa043648aad41f12f9c15109d53679fcb0113e60"
MOFLOW_URL = "https://huggingface.co/fyxfelixfu/moflow/resolve/3ac8fbcce015b17e6bb8a5a983e5cd8ced13eace"


def assets(split):
    name, weight = RE_FILES[split]
    for file in ("args.json", "best_ade_epoch.txt", weight):
        yield f"{RE_URL}/{name}/{file}", Path("Resonance_ICCV2025/weights", name, file)
    mart = f"checkpoints/mart_eth_reproduce/{split}_ckpt_best.pth"
    yield f"{MART_URL}/{mart}", Path("MART_ECCV2024", mart)
    for file in ("checkpoint_best.pt", "cor_fm.yml"):
        path = f"eth_ucy/moflow/{split}/{file}"
        yield f"{MOFLOW_URL}/{path}", Path("MoFlow_CVPR2025/pretrained_hf", path)


def valid(path):
    if not path.is_file() or not path.stat().st_size:
        return False
    if path.suffix in {".pt", ".pth"}:
        # All pinned checkpoints use torch's ZIP format. This rejects partial files and LFS pointers.
        return path.stat().st_size > 1_000_000 and zip_is_readable(path)
    return True


def zip_is_readable(path):
    try:
        with ZipFile(path) as archive:
            return any(name.endswith("/data.pkl") for name in archive.namelist())
    except (BadZipFile, OSError, ValueError):
        return False


def download(url, cached):
    cached.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=cached.parent, suffix=cached.suffix, delete=False) as temp:
            path = Path(temp.name)
        try:
            request = Request(url, headers={"User-Agent": "TTC-STGCNN-Colab-pilot"})
            with urlopen(request, timeout=90) as response, path.open("wb") as target:
                shutil.copyfileobj(response, target)
            if not valid(path):
                raise ValueError(f"Unexpected contents from {url}")
            path.replace(cached)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            path.unlink(missing_ok=True)


def stage_asset(url, relative, cache, repos):
    target = repos / relative
    if valid(target):
        return
    cached = cache / relative
    if not valid(cached):
        print(f"Downloading {relative}", flush=True)
        download(url, cached)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--eth-root", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    args = parser.parse_args()
    bundle = ROOT / "data/idea1_locality/eth_ucy_test_raw.zip"
    with ZipFile(bundle) as archive:
        for name in archive.namelist():
            path = Path(name)
            if len(path.parts) == 2 and path.parts[0] in SPLITS and path.suffix == ".txt":
                dest = args.eth_root / path.parts[0] / "test" / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(name))
    jobs = list(dict.fromkeys(asset for split in args.splits for asset in assets(split)))
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = [pool.submit(stage_asset, url, rel, args.cache, ROOT / "repos_2025") for url, rel in jobs]
        for job in pending:
            job.result()
    print(f"Ready for {', '.join(args.splits)}", flush=True)


if __name__ == "__main__":
    main()
