# DSGT — MEDIQA-CORE 2026 Task 1 (Brain Tumor Subtype Classification)

Inference container for DS@GT ARC - Trimodal Fusion with Task-Specific Gates.

---

## Quick start

### Option A — Docker 

```bash

docker build -t dsgt-mediqa-core-2026 .

docker run --rm \
  -v /path/to/mediqa_test:/data \
  -v /path/to/output:/output \
  dsgt-mediqa-core-2026 \
  --reports_csv /data/test_reports.csv \
  --mri_embeddings_dir /data/MRI_Embeddings_test.zip \
  --histopathology_embeddings_dir /data/Pathology_Embeddings_test.zip \
  --drop_modalities none \
  --output_csv /output/predictions.csv
```

### Option B — Local Python

```bash
pip install -r requirements.txt

python inference.py \
  --reports_csv /path/to/test_reports.csv \
  --mri_embeddings_dir /path/to/MRI_Embeddings_test.zip \
  --histopathology_embeddings_dir /path/to/Pathology_Embeddings_test.zip \
  --drop_modalities none \
  --output_csv predictions.csv
```

## Repository contents

```
.
├── inference.py              # entrypoint
├── model.py                  # CoreBTTrimodalModelTaskGates architecture
├── dataloading.py            # organizer-provided MRI/Histo embedding loader
├── inference_bundle/
│   ├── checkpoints/
│   │   ├── fold_1.pth        # 5 fold checkpoints
│   │   ├── fold_2.pth
│   │   ├── fold_3.pth
│   │   ├── fold_4.pth
│   │   └── fold_5.pth
│   └── report_embeddings_test.pt   # pre-computed Llama-3.1-8B embeddings
├── Dockerfile
├── requirements.txt
└── README.md
```
