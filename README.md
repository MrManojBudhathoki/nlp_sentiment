# Financial Sentiment Classifier

A NumPy implementation of a classifier for financial text using Financial PhraseBank. The repository also includes an experimental FinBERT workflow and a web interface.

## Train the NumPy classifier

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python download.py
python data.py
python train.py
```

The download script retrieves Financial PhraseBank from Hugging Face. Datasets, local evaluation inputs and generated checkpoints are kept out of the repository. The separate FinBERT held-out evaluator requires a local `data/heldout_eval.csv`.
