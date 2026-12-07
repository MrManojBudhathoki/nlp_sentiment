import numpy as np
import pickle
import os

x_train = np.load('processed/x_train.npy')
x_test = np.load('processed/x_test.npy')
y_train = np.load('processed/y_train.npy')
y_test = np.load('processed/y_test.npy')

with open('processed/vocabulary.pkl', 'rb') as f:
    vocabulary = pickle.load(f)
with open('processed/meta.pkl', 'rb') as f:
    meta = pickle.load(f)

PAD_ID = meta['pad_id']
vocab_size = len(vocabulary)
embedding_size = 32
hidden1 = 128
hidden2 = 64
max_length = meta['max_length']

np.random.seed(42)
embedding_table = np.random.randn(vocab_size, embedding_size) * 0.01
embedding_table[PAD_ID] = 0.0  # pad stays zero and is never updated

w1 = np.random.randn(embedding_size, hidden1) * np.sqrt(2 / embedding_size)
b1 = np.zeros(hidden1)
w2 = np.random.randn(hidden1, hidden2) * np.sqrt(2 / hidden1)
b2 = np.zeros(hidden2)
w3 = np.random.randn(hidden2, 1) * np.sqrt(2 / hidden2)
b3 = np.zeros(1)

print(f"W1: {w1.shape}")
print(f"W2: {w2.shape}")
print(f"W3: {w3.shape}")
print(f"Embedding: {embedding_table.shape}  PAD={PAD_ID}")


def relu(z):
    return np.maximum(0, z)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def masked_mean(embedded, token_ids, pad_id=PAD_ID):
    """Average embeddings over real tokens only — ignore PAD positions."""
    mask = (token_ids != pad_id).astype(np.float64)  # (n, seq)
    lengths = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)  # (n, 1)
    # embedded: (n, seq, dim)
    summed = (embedded * mask[:, :, np.newaxis]).sum(axis=1)  # (n, dim)
    return summed / lengths, mask, lengths


epochs = 8000
lr = 0.01
best_test_loss = float('inf')
patience = 25
no_improve = 0
best_w1 = w1.copy()
best_w2 = w2.copy()
best_w3 = w3.copy()
best_b1 = b1.copy()
best_b2 = b2.copy()
best_b3 = b3.copy()
best_embed = embedding_table.copy()

n_pos = (y_train == 1).sum()
n_neg = (y_train == 0).sum()
w_pos = len(y_train) / (2 * n_pos)
w_neg = len(y_train) / (2 * n_neg)

for i in range(epochs):
    embedded_train = embedding_table[x_train]
    embedded_flat, mask, lengths = masked_mean(embedded_train, x_train)

    Layer_1 = relu(np.dot(embedded_flat, w1) + b1)
    Layer_2 = relu(np.dot(Layer_1, w2) + b2)
    Layer_3 = sigmoid(np.dot(Layer_2, w3) + b3)

    Actual_y = y_train
    predicted_y = Layer_3.reshape(-1)

    eps = 1e-15
    predicted_y = np.clip(predicted_y, eps, 1 - eps)
    sample_weights = np.where(Actual_y == 1, w_pos, w_neg)
    Loss = -np.mean(
        sample_weights * (
            Actual_y * np.log(predicted_y) + (1 - Actual_y) * np.log(1 - predicted_y)
        )
    )

    n = len(x_train)

    dL3 = sample_weights * (predicted_y - Actual_y)
    dW3 = (1 / n) * np.dot(Layer_2.T, dL3.reshape(-1, 1))
    dB3 = (1 / n) * np.sum(dL3)
    dL2 = np.dot(dL3.reshape(-1, 1), w3.T)

    relu2 = (Layer_2 > 0).astype(float)
    dL2 = dL2 * relu2
    dW2 = (1 / n) * np.dot(Layer_1.T, dL2)
    dB2 = (1 / n) * np.sum(dL2, axis=0)
    dL1 = np.dot(dL2, w2.T)

    relu1 = (Layer_1 > 0).astype(float)
    dL1 = dL1 * relu1
    dW1 = (1 / n) * np.dot(embedded_flat.T, dL1)
    dB1 = (1 / n) * np.sum(dL1, axis=0)

    # Gradient through masked mean: each real token gets 1/length of d_flat
    d_flat = np.dot(dL1, w1.T)  # (n, emb)
    d_embed = d_flat[:, np.newaxis, :] / lengths[:, :, np.newaxis]  # (n, 1, emb) broadcast
    d_embed = d_embed * mask[:, :, np.newaxis]  # zero out PAD positions

    dW1 = np.clip(dW1, -1, 1)
    dW2 = np.clip(dW2, -1, 1)
    dW3 = np.clip(dW3, -1, 1)
    d_embed = np.clip(d_embed, -1, 1)

    np.add.at(embedding_table, x_train, -lr * d_embed)
    embedding_table[PAD_ID] = 0.0  # never learn a pad vector

    w3 -= lr * dW3
    b3 -= lr * dB3
    w2 -= lr * dW2
    b2 -= lr * dB2
    w1 -= lr * dW1
    b1 -= lr * dB1

    if i == 0 or i % 100 == 0:
        embedded_test = embedding_table[x_test]
        embedded_test_flat, _, _ = masked_mean(embedded_test, x_test)
        L1t = relu(np.dot(embedded_test_flat, w1) + b1)
        L2t = relu(np.dot(L1t, w2) + b2)
        L3t = sigmoid(np.dot(L2t, w3) + b3)
        p_t = np.clip(L3t.reshape(-1), 1e-15, 1 - 1e-15)
        test_loss = -np.mean(
            y_test * np.log(p_t) + (1 - y_test) * np.log(1 - p_t)
        )
        conf = np.maximum(p_t, 1 - p_t).mean()
        print(f"Epoch {i:5d} | Train: {Loss:.4f} | Test: {test_loss:.4f} | Mean conf: {conf:.3f}")

        if test_loss < best_test_loss - 1e-5:
            best_test_loss = test_loss
            no_improve = 0
            best_w1 = w1.copy()
            best_w2 = w2.copy()
            best_w3 = w3.copy()
            best_b1 = b1.copy()
            best_b2 = b2.copy()
            best_b3 = b3.copy()
            best_embed = embedding_table.copy()
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"Early stopping at epoch {i}")
            break

w1, w2, w3 = best_w1, best_w2, best_w3
b1, b2, b3 = best_b1, best_b2, best_b3
embedding_table = best_embed

embedded_test = embedding_table[x_test]
embedded_test_flat, _, _ = masked_mean(embedded_test, x_test)
L1t = relu(np.dot(embedded_test_flat, w1) + b1)
L2t = relu(np.dot(L1t, w2) + b2)
L3t = sigmoid(np.dot(L2t, w3) + b3)
p = L3t.reshape(-1)
test_preds = (p >= 0.5).astype(int)
test_acc = np.mean(test_preds == y_test) * 100
conf = np.maximum(p, 1 - p)

print(f"Test Accuracy: {test_acc:.2f}%")
print(f"Mean confidence: {conf.mean():.3f}  median: {np.median(conf):.3f}")
print(f"Share |p-0.5|<0.1: {(np.abs(p - 0.5) < 0.1).mean():.3f}")

pos_mask = y_test == 1
neg_mask = y_test == 0
print(f"Positive recall: {(test_preds[pos_mask] == 1).mean() * 100:.1f}%  (n={pos_mask.sum()})")
print(f"Negative recall: {(test_preds[neg_mask] == 0).mean() * 100:.1f}%  (n={neg_mask.sum()})")

os.makedirs('models', exist_ok=True)
model_data = {
    'w1': w1,
    'b1': b1,
    'w2': w2,
    'b2': b2,
    'w3': w3,
    'b3': b3,
    'embedding_table': embedding_table,
    'embedding_size': embedding_size,
    'hidden1': hidden1,
    'hidden2': hidden2,
    'pad_id': PAD_ID,
    'unk_id': meta['unk_id'],
    'max_length': max_length,
    'feature_dim': hidden2 + 2,  # L2 features + [P(pos), P(neg)]
}

with open('models/model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("model saved to models/model.pkl")
print(f"Train — positive: {y_train.mean()*100:.1f}%, negative: {(1 - y_train.mean())*100:.1f}%")
print(f"Test  — positive: {y_test.mean()*100:.1f}%, negative: {(1 - y_test.mean())*100:.1f}%")
majority = 1 if y_test.mean() > 0.5 else 0
baseline_acc = max(y_test.mean(), 1 - y_test.mean()) * 100
print(f"Majority-class baseline accuracy: {baseline_acc:.2f}%")
print(f"Downstream feature dim: {model_data['feature_dim']}")
