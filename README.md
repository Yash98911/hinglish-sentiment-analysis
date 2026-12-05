# Hinglish Sentiment Analysis

A deep learning project for classifying Hindi-English code-mixed text into **Negative**, **Neutral**, and **Positive** sentiments using a bidirectional LSTM with a learned attention pooling layer. A Streamlit dashboard displays predicted sentiment, class probabilities, and token attention weights.

## Features

- Text cleaning, whitespace tokenization, vocabulary-based integer encoding, and sequence padding.
- Trainable word embeddings, bidirectional LSTM, attention pooling, and dropout.
- Adam optimization, cross-entropy loss, and early stopping with checkpoint saving.
- Interactive sentiment prediction and probability/attention visualizations.

## Dataset

The training notebook combines `FinalTrainingOnly.tsv` and `sentimentdata.csv`. The two datasets are aligned to the following labels:

| Label | Sentiment | Samples after duplicate/null removal |
|---|---|---:|
| 0 | Negative | 4,733 |
| 1 | Neutral | 5,589 |
| 2 | Positive | 5,789 |
| | Total | 16,111 |

The initial merged dataset contains 17,265 rows. Duplicate removal leaves 16,114 rows, and null removal leaves 16,111. The raw source files and their provenance/licensing information are not included in this repository; obtain the original files before retraining.

## Model architecture

```mermaid
flowchart TD
    A[Hinglish text] --> B[Cleaning and tokenization]
    B --> C[Token IDs and fixed-length padding]
    C --> D[Embedding: 8693 x 64]
    D --> E[Bidirectional LSTM: 32 hidden units per direction]
    E --> F[Linear attention scoring and softmax over time]
    F --> G[Weighted sum: 64-dimensional context]
    G --> H[Dropout: 0.4]
    H --> I[Linear classifier: 64 to 3 logits]
    I --> J[Softmax probabilities and sentiment]
```

| Configuration | Value |
|---|---|
| Vocabulary size (including UNK and PAD) | 8,693 |
| Minimum token frequency | 3 |
| Training sequence length | 30 |
| Current application sequence length | 25 |
| Embedding dimension | 64 |
| LSTM hidden dimension per direction | 32 |
| Dropout | 0.4 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | CrossEntropyLoss |
| Maximum epochs / patience | 10 / 5 |
| Split | 80/20 stratified, random_state=42 |

## Recorded evaluation results

Best checkpoint: epoch 3 (validation loss 0.8604). Early stopping occurred at epoch 8.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.60 | 0.65 | 0.62 | 947 |
| Neutral | 0.48 | 0.47 | 0.48 | 1,118 |
| Positive | 0.69 | 0.66 | 0.67 | 1,158 |
| Macro average | 0.59 | 0.59 | 0.59 | 3,223 |
| Weighted average | 0.59 | 0.59 | 0.59 | 3,223 |

**Recorded accuracy: 59.14%.** These are saved notebook results on the holdout set also used for checkpoint selection, not an independent final test benchmark.

## Repository structure

```text
hinglish-sentiment-analysis/
├── app.py                            # Streamlit inference dashboard
├── hinglish_sentiment_analysis.ipynb # Data preparation, training, evaluation
├── best_model.pth                    # Saved PyTorch model state dictionary
├── vocab.pkl                         # Token-to-ID mapping
├── requirements.txt                 # Application dependencies
└── README.md
```

## Run locally

Use a terminal in the repository directory:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed in the terminal (typically http://localhost:8501). The supplied checkpoint and vocabulary are sufficient for inference. For notebook training, also install `jupyter` and `seaborn` and place the two source datasets in the notebook directory.

## Example inputs

| Text | Intended sentiment (illustrative, not verified predictions) |
|---|---|
| yeh movie bahut achhi thi | Positive |
| mujhe yeh product bilkul pasand nahi aaya | Negative |
| meeting kal 10 baje hai | Neutral |

## Limitations and future improvements

- Use identical cleaning and sequence lengths in training and inference.
- Build vocabulary using only training text, and check duplicates after normalization.
- Create independent training, validation, and test splits before fitting vocabulary or selecting checkpoints.
- Mask padding in attention and use packed or otherwise length-aware recurrent sequences.
- Improve handling of transliteration variants, emojis, negation, sarcasm, and unseen words.
- Compare against TF-IDF + Logistic Regression/SVM and multilingual pretrained transformer baselines.
- Treat softmax probabilities as uncalibrated model scores; attention weights are not definitive explanations of causal word influence.
- Pin dependency versions for reproducibility and load only trusted serialized artifacts.

## Tech stack

Python, PyTorch, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit.
