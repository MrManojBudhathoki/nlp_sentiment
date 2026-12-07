import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
import pickle
import os

df = pd.read_csv('data/financial_phrasebank.csv')

df = df[df['label'] != 1]
df['label'] = df['label'].map({0: 0, 2: 1})
nltk.download('stopwords', quiet=True)

keep_words = {'no', 'not', 'nor', 'neither', 'up', 'down', 'above', 'below', 'never', 'against'}
stop_words = set(stopwords.words('english')) - keep_words

NEGATION_WORDS = {'not', 'no', 'never', 'neither', 'nor'}


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)


def merge_negation(text):
    words = text.split()
    merged = []
    skip_next = False
    for i, w in enumerate(words):
        if skip_next:
            skip_next = False
            continue
        if w in NEGATION_WORDS and i + 1 < len(words):
            merged.append(f"{w}_{words[i + 1]}")
            skip_next = True
        else:
            merged.append(w)
    return ' '.join(merged)


df['cleaned'] = df['sentence'].apply(clean_text)
df['cleaned'] = df['cleaned'].apply(merge_negation)

print(df[['sentence', 'cleaned']].head(5))
print(f"\nAverage words per sentence before: {df['sentence'].apply(lambda x: len(x.split())).mean():.1f}")
print(f"Average words per sentence after:  {df['cleaned'].apply(lambda x: len(x.split())).mean():.1f}")

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

split = int(len(df) * 0.8)
train_df = df.iloc[:split]
test_df = df.iloc[split:]

print(len(train_df))
print(len(test_df))


def build_vocabulary(sentences):
    # PAD and UNK must be separate — padding must never share UNK's embedding
    vocabulary = {'<PAD>': 0, '<UNK>': 1}
    index = 2
    for sentence in sentences:
        for word in sentence.split():
            if word not in vocabulary:
                vocabulary[word] = index
                index += 1
    return vocabulary


vocab = build_vocabulary(train_df['cleaned'])
PAD_ID = vocab['<PAD>']
UNK_ID = vocab['<UNK>']
MAX_LENGTH = 30


def tokenize(sentence, vocab, max_length=MAX_LENGTH):
    words = sentence.split()
    tokens = [vocab.get(word, UNK_ID) for word in words]
    tokens = tokens[:max_length]
    while len(tokens) < max_length:
        tokens.append(PAD_ID)
    return tokens


sample = train_df['cleaned'].iloc[0]
print(f"Sentence: {sample}")
print(f"Tokens:   {tokenize(sample, vocab)}")
print(f"Length:   {len(tokenize(sample, vocab))}")

x_train = np.array([tokenize(s, vocab) for s in train_df['cleaned']], dtype=np.int64)
x_test = np.array([tokenize(s, vocab) for s in test_df['cleaned']], dtype=np.int64)
y_train = train_df['label'].values.astype(np.float64)
y_test = test_df['label'].values.astype(np.float64)

print(f'X_train shape: {x_train.shape}')
print(f"x_test shape:  {x_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape:  {y_test.shape}")
print(f"Pad fraction:  {(x_train == PAD_ID).mean():.3f}")
print(f"Mean real tokens/sample: {(x_train != PAD_ID).sum(axis=1).mean():.1f}")

os.makedirs('processed', exist_ok=True)
np.save('processed/x_train.npy', x_train)
np.save('processed/x_test.npy', x_test)
np.save('processed/y_train.npy', y_train)
np.save('processed/y_test.npy', y_test)

meta = {
    'pad_id': PAD_ID,
    'unk_id': UNK_ID,
    'max_length': MAX_LENGTH,
}
with open('processed/vocabulary.pkl', 'wb') as f:
    pickle.dump(vocab, f)
with open('processed/meta.pkl', 'wb') as f:
    pickle.dump(meta, f)

print(f"Saved x_train: {x_train.shape}")
print(f"Saved x_test:  {x_test.shape}")
print(f"Vocabulary size: {len(vocab)}")
print("All saved")
