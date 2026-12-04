# EuroSAT RGB training data

This directory contains the 27,000 JPEG images used by the project's land-cover training workflow. The source dataset is [EuroSAT](https://github.com/phelber/EuroSAT), a Sentinel-2 land-use and land-cover classification dataset. These labels describe land cover, not water quality or pollution.

| Class folder | Images |
| --- | ---: |
| AnnualCrop | 3,000 |
| Forest | 3,000 |
| HerbaceousVegetation | 3,000 |
| Highway | 2,500 |
| Industrial | 2,500 |
| Pasture | 2,000 |
| PermanentCrop | 2,500 |
| Residential | 3,000 |
| River | 2,500 |
| SeaLake | 3,000 |
| **Total** | **27,000** |

From the repository root, install the research dependencies and generate the resized training arrays:

```bash
python -m pip install -r requirements-research.txt
python preprocessing/prepare_dataset.py
```

The preparation script resizes images to 128 × 128 and writes `outputs/images.npy` and `outputs/labels.npy`. The image array is approximately 1.26 GiB and is excluded from version control because it can be rebuilt from these source images. It is not needed to run the dashboard with the saved model.

The current preparation script reads OpenCV BGR images, while dashboard inference uses PIL RGB. See the main README's preprocessing caveat before retraining or interpreting predictions. Dataset attribution and applicable terms are provided by the [EuroSAT authors](https://github.com/phelber/EuroSAT).
