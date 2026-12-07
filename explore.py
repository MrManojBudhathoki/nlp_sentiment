import pandas as pd

df = pd.read_csv('data/financial_phrasebank.csv')

print(df.shape)
print(df.head(10))
print(df.columns.tolist())
print(df['label'].value_counts())

# Add this to explore.py
print(df[df['label'] == 0]['sentence'].head(3))
print("---")
print(df[df['label'] == 1]['sentence'].head(3))
print("---")
print(df[df['label'] == 2]['sentence'].head(3))