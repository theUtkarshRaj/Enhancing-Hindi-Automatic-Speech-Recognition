# Enhancing Hindi Automatic Speech Recognition

Fine-tuning and evaluating **OpenAI Whisper-small** for **Hindi** automatic speech recognition (ASR), with systematic error analysis and lightweight post-processing experiments.

## Overview

This repository contains two Jupyter notebooks and exported result tables:

- **Training notebook** — Load and preprocess Hindi speech data, build Whisper-compatible features, and fine-tune `openai/whisper-small` under tight GPU/RAM limits (e.g. frozen encoder, gradient checkpointing, mixed precision).
- **Evaluation notebook** — Load baseline and fine-tuned checkpoints, measure performance (including WER on FLEURS Hindi), sample and categorize errors, and explore fixes such as matra repair, number normalisation, English-word tagging, Hindi spell-checking review, and lattice-based WER analysis.

Training was originally run in a **Kaggle T4** environment with internet enabled; checkpoint paths and dataset locations in the notebooks may need to be adjusted for your own machine or cloud setup.

## Repository layout

| Path | Description |
|------|-------------|
| `whisper_hindi_training.ipynb` | Data preprocessing and model fine-tuning |
| `whisper_hindi_evaluation.ipynb` | Evaluation, error analysis, and post-processing experiments |
| `Outputs/` | CSV exports (WER tables, error samples/taxonomy, normalisation and tagging outputs, lattice WER, etc.) |

## Requirements

- Python 3.x
- Dependencies and pinned versions are installed in the first cells of each notebook (e.g. `transformers`, `datasets`, `evaluate`, `jiwer`, `librosa`, and related packages).

## How to use

1. Open the training notebook and run cells in order (configure paths, credentials, and dataset access as needed for your environment).
2. After training, point the evaluation notebook to your saved checkpoint (or equivalent dataset path if you mirror that layout).
3. Inspect generated tables under `Outputs/` or reproduce them by running the evaluation notebook.

## Results

Summaries and intermediate artefacts are committed as CSV files under `Outputs/` for reproducibility and quick inspection without re-running all GPU-heavy steps.

## Author

Utkarsh Raj
