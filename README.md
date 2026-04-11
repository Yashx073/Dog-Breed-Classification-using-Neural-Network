# Dog Breed Classification using Neural Network

End-to-end multi-class dog breed classification using TensorFlow, TensorFlow Hub, and Streamlit.

This project includes:
- A training pipeline for the Kaggle Dog Breed Identification dataset
- A validation/evaluation script with classification metrics and confusion matrix
- A polished Streamlit web app for image-based breed prediction

## Project Structure

- `main.py`: Trains the model and saves artifacts (`dog_breed_model.keras`, `dog_breeds.npy`)
- `evaluation_metrics.py`: Loads the saved model and computes evaluation metrics
- `app.py`: Streamlit UI for interactive dog breed prediction
- `dog_vision (1).ipynb`: Original notebook version of the workflow

## Project Internal Working

This project works in 3 connected stages: training, evaluation, and interactive inference.

1. Data Ingestion and Label Encoding
- `labels.csv` is read to get image IDs and breed names.
- Image IDs are mapped to image paths in `dog-breed-identification/train`.
- Breed strings are converted into one-hot label vectors using the sorted unique breed list.

2. Image Preprocessing Pipeline
- Each image is read as JPEG, decoded into 3 channels (RGB), normalized to float values in `[0, 1]`, and resized to `224x224`.
- TensorFlow `tf.data` pipelines create shuffled training batches and non-shuffled validation/test batches.

3. Model Architecture and Training
- The classifier uses a TensorFlow Hub MobileNetV2 feature extractor inside a `tf.keras.Sequential` model.
- A final Dense softmax layer maps extracted features to the total number of breeds.
- The model is trained with categorical cross-entropy loss, Adam optimizer, and accuracy metric.
- Early stopping monitors validation accuracy and restores best weights.

4. Artifact Saving
- After training, two artifacts are saved in project root:
    - `dog_breed_model.keras`: full trained model
    - `dog_breeds.npy`: ordered breed names used for decoding predictions

5. Evaluation Flow
- The saved model is reloaded with TensorFlow Hub custom objects.
- Validation data is rebuilt with the same preprocessing logic to keep train/eval consistency.
- Predictions are converted from probabilities to class indices using `argmax`.
- Metrics include accuracy, precision, recall, F1 (macro and weighted), log loss, classification report, and confusion matrix.

6. Streamlit Inference Flow
- The app loads `dog_breed_model.keras` and `dog_breeds.npy` once and caches them.
- User uploads an image (`jpg/jpeg/png`), which is resized and normalized to match model input format.
- The model outputs class probabilities; top-5 classes are selected and shown with confidence bars.

7. Why Consistency Matters
- Training, evaluation, and app inference all use the same image size (`224`) and normalization strategy.
- This prevents preprocessing mismatch and helps keep real-world app predictions aligned with validation behavior.

## Dataset

The scripts expect this folder layout:

```text
dog-breed-identification/
├── labels.csv
└── train/
    ├── 000bec180eb18c7604dcecc8fe0dba07.jpg
    ├── ...
```

Place `dog-breed-identification` in the project root (same directory as `main.py`).

## Environment Setup

Create and activate your Python environment, then install dependencies:

```bash
pip install tensorflow tensorflow-hub numpy pandas scikit-learn matplotlib pillow streamlit
```

If you are using the local `.tf-venv` shown in the code comments, use:

```bash
prime-run .tf-venv/bin/pip install tensorflow tensorflow-hub numpy pandas scikit-learn matplotlib pillow streamlit
```

## Train the Model

Run:

```bash
prime-run .tf-venv/bin/python main.py
```

Outputs generated in the project root:
- `dog_breed_model.keras`
- `dog_breeds.npy`

## Evaluate the Model

Run:

```bash
prime-run .tf-venv/bin/python evaluation_metrics.py
```

This prints:
- Accuracy
- Precision (macro/weighted)
- Recall (macro/weighted)
- F1 score (macro/weighted)
- Log loss
- Classification report
- Confusion matrix plot

## Run the Streamlit App

After training, launch:

```bash
prime-run .tf-venv/bin/streamlit run app.py
```

Open the displayed local URL in your browser, upload a dog image, and view top-5 breed predictions with confidence scores.

## Notes

- `app.py` expects both `dog_breed_model.keras` and `dog_breeds.npy` to exist. If they are missing, train first with `main.py`.
- Default image size is `224x224`.
- `main.py` uses a TensorFlow Hub MobileNetV2 classifier backbone.
- To run faster experiments, set `NUM_IMAGES` in `main.py` to a smaller integer.

## Future Improvements

- Add a `requirements.txt` file for reproducible installs
- Add model checkpointing and resume support
- Add top-k accuracy and per-class metrics export
- Add Docker support for deployment
