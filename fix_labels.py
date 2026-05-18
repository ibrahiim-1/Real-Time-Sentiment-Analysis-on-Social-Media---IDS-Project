import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download VADER lexicon
nltk.download('vader_lexicon', quiet=True)

# Initialize VADER
sia = SentimentIntensityAnalyzer()

# Load the dataset
print("Loading dataset...")
file_path = "Social_Media_Sentiment_Analysis_AI_Trends_2026.csv"
df = pd.read_csv(file_path)

print(f"Original shape: {df.shape}")

# Define a function to get sentiment label and score
def get_vader_sentiment(text):
    if pd.isna(text):
        return "Neutral", 0.0
    
    scores = sia.polarity_scores(str(text))
    compound_score = scores['compound']
    
    # Classify based on compound score
    if compound_score >= 0.05:
        label = "Positive"
    elif compound_score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
        
    return label, compound_score

# Apply to dataset
print("Analyzing text and assigning new sentiment labels...")
results = df['post_text'].apply(get_vader_sentiment)

# Update the columns
df['sentiment_label'] = [r[0] for r in results]
df['sentiment_score'] = [r[1] for r in results]

# Print sample to verify
print("\nSample of corrected labels:")
print(df[['post_text', 'sentiment_label', 'sentiment_score']].head(10).to_string())

# Save back to CSV
print(f"\nSaving corrected dataset to {file_path}...")
df.to_csv(file_path, index=False)
print("Done! Dataset is now correctly labeled.")
