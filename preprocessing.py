import pandas as pd
import re

# Load dataset
df = pd.read_csv("data/reviews.csv")

# Text cleaning function
def clean_text(text):

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# Apply cleaning
df["cleaned_review"] = df["review"].apply(clean_text)

# Display results
print(df[["review", "cleaned_review"]].head())

# Save cleaned dataset
df.to_csv("data/cleaned_reviews.csv", index=False)

print("\nText Cleaning Completed!")