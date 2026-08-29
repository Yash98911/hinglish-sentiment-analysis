import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import re
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Hinglish Sentiment Classifier", page_icon="💬", layout="centered")

# ============================================================
# MODEL ARCHITECTURE (same class used during training)
# ============================================================
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super(SentimentLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        attn_scores = self.attention(lstm_out)
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        context = self.dropout(context)
        output = self.fc(context)
        return output, attn_weights


# ============================================================
# LOAD VOCAB + MODEL
# ============================================================
@st.cache_resource
def load_vocab():
    with open('vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)
    return vocab


@st.cache_resource
def load_model(vocab_size):
    model = SentimentLSTM(vocab_size, 64, 32, 3)   # match your trained architecture exactly
    model.load_state_dict(torch.load('best_model.pth', map_location=torch.device('cpu')))
    model.eval()
    return model


vocab = load_vocab()
model = load_model(len(vocab))


# ============================================================
# CLEANING + PREDICTION FUNCTIONS
# ============================================================
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[,*"\']', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def predict_sentence(raw_text, model, vocab, max_len=25):
    text = clean_text(raw_text)
    tokens = text.split()
    encoded = [vocab.get(w, vocab['<UNK>']) for w in tokens]
    encoded = encoded[:max_len] + [vocab['<PAD>']] * max(0, max_len - len(encoded))
    tokens = tokens[:max_len]

    x = torch.tensor([encoded])

    with torch.no_grad():
        output, attn = model(x)
        probs = F.softmax(output, dim=1).squeeze().numpy()

    weights = attn.squeeze().numpy()[:len(tokens)]
    labels = ['Negative', 'Neutral', 'Positive']
    pred = labels[probs.argmax()]

    return tokens, weights, pred, probs


# ============================================================
# UI
# ============================================================
st.title("💬 Hinglish Sentiment Classifier")

user_input = st.text_area(
    "Enter a Hinglish sentence:",
    placeholder="e.g. yeh movie bahut achhi thi mujhe pasand aayi",
    height=100
)

if st.button("Analyze Sentiment", type="primary"):
    if user_input.strip() == "":
        st.warning("Pehle kuch text likho bhai!")
    else:
        tokens, weights, pred, probs = predict_sentence(user_input, model, vocab)

        if len(tokens) == 0:
            st.error("Cleaning ke baad koi word nahi bacha — kuch aur text try karo.")
        else:
            # ---- Prediction Result ----
            color_map = {'Negative': '🔴', 'Neutral': '🟡', 'Positive': '🟢'}
            st.subheader(f"{color_map[pred]} Prediction: {pred}")

            # ---- Confidence Bar Chart ----
            st.markdown("**Model Confidence**")
            fig1, ax1 = plt.subplots(figsize=(6, 2.5))
            labels = ['Negative', 'Neutral', 'Positive']
            colors = ['#d62728', '#ff7f0e', '#2ca02c']
            bars = ax1.barh(labels, probs, color=colors)
            ax1.set_xlim(0, 1)
            ax1.set_xlabel("Probability")
            for bar, prob in zip(bars, probs):
                ax1.text(prob + 0.02, bar.get_y() + bar.get_height()/2, f'{prob:.1%}', va='center', fontsize=9)
            st.pyplot(fig1)

            # ---- Attention Weights Chart ----
            st.markdown("**Which words influenced the prediction most?**")
            fig2, ax2 = plt.subplots(figsize=(max(6, len(tokens)*0.9), 3))
            ax2.bar(tokens, weights, color='#4c72b0')
            ax2.set_ylabel("Attention Weight")
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            st.pyplot(fig2)

st.divider()