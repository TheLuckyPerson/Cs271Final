# AI Art Detection Using an Autoencoder Trained on Human Art

This repository contains the code used to reproduce the experiments in **AI Art Detection Using an Autoencoder Trained on Human Art**.

The project evaluates whether an autoencoder trained exclusively on human artwork can identify AI-generated artwork using reconstruction error. Its performance is compared against supervised CNN classifiers trained on human artwork and one AI generation category.

## Installation

Install the required Python dependencies using `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Dataset Setup

The experiments use the [Real AI Art dataset from Kaggle](https://www.kaggle.com/datasets/ravidussilva/real-ai-art).

1. Download the dataset from Kaggle.
2. Extract the downloaded folder.
3. Place the extracted dataset contents in:

   ```text
   AI-Art-dataset-main/data/raw/AI-ArtBench/
   ```

Make sure the dataset files and folders are located inside `AI-ArtBench` before running the preparation scripts.

## Running the Experiments

### 1. Autoencoder Experiment

The autoencoder is trained exclusively on human artwork. It uses reconstruction error to distinguish human artwork from AI-generated artwork.

Run the following scripts from the repository root, in order:

**Step 1: Prepare the dataset**

```bash
python prepare_data.py
```

**Step 2: Train the autoencoder**

```bash
python train_autoencoder.py
```

**Step 3: Evaluate the autoencoder**

```bash
python evaluate_autoencoder.py
```

### 2. CNN Experiments

The CNN experiments train supervised classifiers using human artwork and one AI generation category. Separate experiments are performed for the two AI generation categories.

Run the following scripts from the repository root, in order:

**Step 1: Prepare the CNN datasets**

```bash
python prepare_cnn_data.py
```

**Step 2: Train the CNN models**

```bash
python train_cnn.py
```

**Step 3: Evaluate the CNN models**

```bash
python evaluate_cnn.py
```

## Experiment Workflow

| Experiment | Preparation | Training | Evaluation |
|---|---|---|---|
| Autoencoder | `prepare_data.py` | `train_autoencoder.py` | `evaluate_autoencoder.py` |
| CNN | `prepare_cnn_data.py` | `train_cnn.py` | `evaluate_cnn.py` |

Run the preparation script before training its corresponding model. Run the evaluation script after training is complete.

## Reproducibility

The experiments use a fixed random seed of 42 for dataset preparation and model training. Use the same dataset and follow the script order above to reproduce the original experiment.