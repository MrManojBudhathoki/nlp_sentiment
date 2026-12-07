import os

from datasets import load_dataset
# Load dataset
ds = load_dataset("takala/financial_phrasebank", "sentences_allagree")
# Convert train split to pandas
df = ds["train"].to_pandas()
# Create folder if it doesn't exist
os.makedirs("data", exist_ok=True)
# Save CSV
output_path = "data/financial_phrasebank.csv"
df.to_csv(output_path, index=False)

print(f"Saved {output_path}")