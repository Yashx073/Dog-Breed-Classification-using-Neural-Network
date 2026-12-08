# Houndbook · Dog breed classifier

Houndbook takes a dog photo and returns five ranked breed matches. A sample photo and a 4.7 MiB pretrained model ship with the repository, so you can try the Streamlit app immediately after installing its dependencies. Predictions run on the machine hosting the app.

## UI screenshots

On desktop, the photo appears beside its five highest-scoring breed matches.

![Desktop classifier showing a golden retriever photo and five breed matches](docs/app-preview.jpg)

On a phone, scroll below the uploaded photo to see the ranked results.

| Mobile upload | Mobile results |
| --- | --- |
| ![Mobile upload screen with a selected golden retriever photo](docs/mobile-upload.jpg) | ![Mobile breed analysis showing the golden retriever match, four alternatives and their scores](docs/mobile-results.jpg) |

## Run locally

Use **Python 3.11**. From the repository root, create and activate a virtual environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. Then run the same commands on either platform.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Upload a JPEG or PNG of one dog, up to 12 MB and 24 megapixels. Matching starts automatically. Removing the upload restores the sample.

## What the scores mean

The built-in SqueezeNet 1.1 model scores 1,000 ImageNet classes. Houndbook displays its five highest-scoring domestic dog labels from a set of 118. Each percentage retains its share of the original 1,000-class distribution. The app flags photos whose highest-scoring class falls outside the dog labels. Scores indicate visual similarity and cannot establish a dog's ancestry.

The optional MobileNetV2 classifier learns the labels in your Kaggle training data. A full training run covers the competition's 120 breeds. Its percentages use that model's breed classes, so the two models can give different scores for the same photograph.

## Train your own model

Download and extract the labeled training photos and CSV from the [Kaggle Dog Breed Identification competition](https://www.kaggle.com/competitions/dog-breed-identification/data).

```text
dog-breed-identification/
├── labels.csv          # columns: id, breed
└── train/
    └── <id>.jpg
```

Place this folder in the repository root or pass its path with `--data-dir`. Install the training dependencies in the same Python 3.11 environment.

```bash
python -m pip install -r requirements-training.txt
python main.py
python evaluation_metrics.py
```

Training downloads the ImageNet MobileNetV2 backbone on first use, freezes its feature extractor, and fits a softmax layer. The pipeline resizes images to 224 × 224 and uses a seeded 80/20 training and validation split. Early stopping monitors validation accuracy. TensorBoard logs go in `logs/`.

Training writes `dog_breed_model.keras` and `dog_breeds.npy` in the repository root by default. The app selects the local model when both files are present. Open **Model settings** to switch back to SqueezeNet. Load only local artifacts you trust. Earlier TensorFlow Hub exports may require the Hub module cache or a network connection, and older NumPy label files use pickle.

For a shorter experiment in a separate directory, use the same CSV and image limit for training and evaluation so the validation photos match.

```bash
python main.py --epochs 2 --num-images 1000 --output-dir models/experiment
python evaluation_metrics.py --num-images 1000 --model-dir models/experiment
```

Evaluation prints accuracy, macro and weighted precision, recall and F1, log loss, and a per-breed report. Add `--plot` to open the confusion matrix. To use an experiment in the app, place its two exported files together in the repository root.

## Development

```bash
python -m unittest discover -s tests -v
```

The app tests exercise inference with the bundled model, image validation and the initial Streamlit screen. Installing the training requirements also enables tests for the dataset split and evaluation with missing validation classes. GitHub Actions runs both dependency configurations on pushes and pull requests.

| File | Purpose |
| --- | --- |
| `app.py`, `style.css` | Streamlit interface and responsive layout |
| `classifier.py` | Image decoding, model loading and ranked predictions |
| `training_data.py`, `main.py` | Kaggle input pipeline and MobileNetV2 training |
| `evaluation_metrics.py` | Validation metrics and optional confusion matrix |
| `dog_vision (1).ipynb` | Original exploratory TensorFlow Hub notebook |

The dataset, virtual environments, credentials, logs and locally trained weights are excluded from Git. The bundled inference model, sample photograph and font have their own [sources and license notices](assets/ATTRIBUTION.md).
