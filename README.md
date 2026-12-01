# Ghost Voices: Revisited

LT2326 – Machine Learning for Statistical NLP: Advanced

## Project

Text classification of African, European, and Native American
folktales using BoW, CNN, and BiLSTM classifiers.

## Repository structure

- `notebooks/` – Data preparation, model training, and evaluation.
- `data/processed/` – Prepared training and validation datasets.
- `models/` – Saved classifiers and associated model artifacts.
- `results/` – Experimental results and visualizations.

## Implementation

The numbered notebooks (00–13) document the implementation
and experimental workflow in chronological order.

The final comparative evaluation is presented in
`13_comparative_evaluation.ipynb`.

## Dependencies

- Python
- Jupyter
- PyTorch
- scikit-learn
- NumPy
- pandas
- Matplotlib
- joblib

## Data availability

The prepared FULL and TRUN training datasets and the full
validation dataset are included. Raw source texts and the
separate ATU 175 test dataset are not currently included.
These are required to reproduce the complete workflow.