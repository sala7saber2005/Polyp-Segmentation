# download.py
# Download the two datasets into data/ (they are not in the repository):
#
#   python data/download.py              # Kvasir-SEG  -> data/dataset.zip
#   python data/download.py --external   # CVC-ClinicDB -> data/cvc_clinicdb/
#
# Then run python src/data.py (and python src/data.py --external) to resize them.
# Read the licence of each dataset on its page before using it (see data/README.md).


import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import project_path

KVASIR_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
CVC_REPOSITORY = "berkaytrhn/cvc-clinicdb"     # PNG mirror on Hugging Face


def download_kvasir():
    """Download the Kvasir-SEG ZIP file to the path of "dataset_zip"."""
    target = project_path("dataset_zip")
    if target.exists():
        print(f"Already there: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    print(f"Downloading {KVASIR_URL} ...")
    with urllib.request.urlopen(KVASIR_URL) as response, open(partial, "wb") as file:
        shutil.copyfileobj(response, file)
    partial.rename(target)
    print(f"Saved {target}. Next: python src/data.py")


def download_cvc():
    """Download CVC-ClinicDB from its Hugging Face mirror (needs huggingface_hub)."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("Needs huggingface_hub: pip install huggingface_hub")
    target = project_path("external_source").parent
    snapshot_download(repo_id=CVC_REPOSITORY, repo_type="dataset", local_dir=target,
                      allow_patterns=["CVC-ClinicDB/**", "*.csv", "README.md"])
    print(f"Saved {target}. Next: python src/data.py --external")


def main():
    """Download Kvasir-SEG, or CVC-ClinicDB with --external."""
    parser = argparse.ArgumentParser(description="Download the datasets")
    parser.add_argument("--external", action="store_true",
                        help="download the second dataset (CVC-ClinicDB)")
    args = parser.parse_args()
    if args.external:
        download_cvc()
    else:
        download_kvasir()


if __name__ == "__main__":
    main()
