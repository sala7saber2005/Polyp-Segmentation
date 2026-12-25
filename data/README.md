# Data

The images are not in the repository. Kvasir-SEG has 1000 colonoscopy images with polyp
masks.

1. Run `python data/download.py`, or download it from
   https://datasets.simula.no/kvasir-seg/ (licence and citation are on that page) and
   save the ZIP file here as `dataset.zip`. It must contain the folders `images` and
   `masks`.
3. Run `python src/data.py`. It writes 512 x 512 PNG files to `resized_dataset/`.

## Second dataset: CVC-ClinicDB (evaluation only)

612 colonoscopy images with polyp masks from another hospital (Bernal et al., 2015).
Official page and terms: https://polyp.grand-challenge.org/CVCClinicDB/ (research use).
This project uses the PNG mirror https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb

1. Run `python data/download.py --external`, or download it yourself (needs
   `pip install huggingface_hub`):

   ```python
   from huggingface_hub import snapshot_download
   snapshot_download(repo_id="berkaytrhn/cvc-clinicdb", repo_type="dataset",
                     local_dir="data/cvc_clinicdb",
                     allow_patterns=["CVC-ClinicDB/**", "*.csv", "README.md"])
   ```

2. Run `python src/data.py --external`. It writes 512 x 512 PNG files to
   `external_dataset/`.
