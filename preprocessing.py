# =============================================================================
#  PREPROCESSING SCRIPT — Social Media Sentiment Analysis & AI Trends 2026
#  Project    : Real-Time Sentiment Analysis on Social Media
#  Team       : Muhammad Ibrahim | Wajhi Ur Rehman | Muhammad Zohaib Malik
#  Course     : CSC487 — Bahria University Islamabad | Spring 2026
#  Supervisor : Ms. Iqra Javed
#  Dataset    : Social_Media_Sentiment_Analysis_AI_Trends_2026.csv
#               2,200 rows × 27 columns
#
#  Pipeline steps:
#    1.  Load & inspect
#    2.  Handle missing values
#    3.  Fix data types
#    4.  Drop / deduplicate
#    5.  Text cleaning  (lowercase → URLs → mentions → hashtags →
#                        punctuation → digits → extra whitespace)
#    6.  Stopword removal  (built-in list — no NLTK download needed)
#    7.  Tokenisation
#    8.  Lemmatisation  (rule-based suffix stripping)
#    9.  Rejoined clean text column
#   10.  Feature engineering  (TF-IDF matrix + numeric/categorical features)
#   11.  Label encoding  (sentiment, emotion, topic, platform, language)
#   12.  Numeric scaling  (Min-Max on engagement / follower / score columns)
#   13.  Final dataset saved to:
#          preprocessed_data.csv          ← full cleaned dataframe
#          tfidf_matrix.csv               ← TF-IDF sparse matrix (dense export)
#          label_encoders_info.txt        ← class mapping reference
# =============================================================================

import re
import string
import warnings
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# BUILT-IN ENGLISH STOPWORD LIST
# (avoids any NLTK / internet download requirement)
# ─────────────────────────────────────────────────────────────────────────────
STOPWORDS = {
    "a","about","above","after","again","against","all","am","an","and",
    "any","are","as","at","be","because","been","before","being","below",
    "between","both","but","by","can","cant","could","couldnt","did","didnt",
    "do","does","doesnt","doing","dont","down","during","each","few","for",
    "from","further","get","got","had","hadnt","has","hasnt","have","havent",
    "having","he","her","here","hers","herself","him","himself","his","how",
    "i","if","im","in","into","is","isnt","it","its","itself","just","like",
    "me","more","most","mustnt","my","myself","neednt","no","nor","not","now",
    "of","off","on","once","only","or","other","our","ours","ourselves","out",
    "over","own","really","rt","same","shant","she","should","shouldnt","so",
    "some","such","than","that","the","their","theirs","them","themselves",
    "then","there","these","they","this","those","through","to","too","under",
    "until","up","us","very","via","was","wasnt","we","were","werent","what",
    "when","where","which","while","who","whom","why","will","with","wont",
    "would","wouldnt","you","your","yours","yourself","yourselves","youre",
}

# ─────────────────────────────────────────────────────────────────────────────
# RULE-BASED LEMMATISER
# Handles the most common English suffixes without any external model.
# ─────────────────────────────────────────────────────────────────────────────
LEMMA_EXCEPTIONS = {
    "was": "be", "were": "be", "is": "be", "are": "be", "been": "be",
    "having": "have", "has": "have", "had": "have",
    "doing": "do", "does": "do", "did": "do",
    "going": "go", "went": "go", "gone": "go",
    "saying": "say", "said": "say", "says": "say",
    "getting": "get", "got": "get", "gotten": "get",
    "making": "make", "made": "make",
    "taking": "take", "took": "take", "taken": "take",
    "coming": "come", "came": "come",
    "seeing": "see", "saw": "see", "seen": "see",
    "knowing": "know", "knew": "know", "known": "know",
    "thinking": "think", "thought": "think",
    "loving": "love", "loved": "love",
    "hating": "hate", "hated": "hate",
    "people": "person", "men": "man", "women": "woman",
    "children": "child", "lives": "life", "leaves": "leaf",
}


def lemmatise_word(word: str) -> str:
    """
    Simple rule-based lemmatiser.
    Checks exceptions dictionary first, then strips common suffixes.
    """
    if word in LEMMA_EXCEPTIONS:
        return LEMMA_EXCEPTIONS[word]

    # -ing  (running → run, hoping → hope)
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        if stem.endswith(stem[-1]) and len(stem) > 3:   # doubled consonant
            stem = stem[:-1]
        elif stem.endswith("e"):                          # hope + ing → hop+e
            pass
        else:
            stem = stem + "e"                             # add back silent e
        # only keep if stem is at least 3 chars and looks word-like
        if len(stem) >= 3 and re.match(r"^[a-z]+$", stem):
            return stem
        return word[:-3] if len(word[:-3]) >= 3 else word

    # -ed   (played → play, hoped → hope)
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if stem.endswith(stem[-1]) and len(stem) > 3:
            stem = stem[:-1]
        if len(stem) >= 3:
            return stem
        return word[:-1]    # at least strip the 'd'

    # -ly   (quickly → quick)
    if word.endswith("ly") and len(word) > 4:
        return word[:-2]

    # -tion / -sion  (decision → decide)
    if word.endswith("tion") and len(word) > 6:
        return word[:-4] + "e"
    if word.endswith("sion") and len(word) > 6:
        return word[:-4] + "d"

    # -ness (happiness → happy — simplified)
    if word.endswith("ness") and len(word) > 6:
        return word[:-4]

    # -er / -est  (bigger → big — simplified)
    if word.endswith("er") and len(word) > 4:
        return word[:-2]
    if word.endswith("est") and len(word) > 5:
        return word[:-3]

    # -s / -es (cats → cat, boxes → box)
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]

    return word


# ─────────────────────────────────────────────────────────────────────────────
# TEXT CLEANING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Full text cleaning pipeline:
      1. Lowercase
      2. Remove URLs
      3. Remove @mentions
      4. Remove #hashtags
      5. Remove punctuation & special characters
      6. Remove digits
      7. Collapse extra whitespace
    """
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)          # URLs
    text = re.sub(r"@\w+", "", text)                       # @mentions
    text = re.sub(r"#\w+", "", text)                       # #hashtags
    text = re.sub(r"[^a-z\s]", "", text)                  # punctuation / digits
    text = re.sub(r"\s+", " ", text).strip()               # whitespace
    return text


def tokenise(text: str) -> list:
    """Split cleaned text into word tokens."""
    return text.split()


def remove_stopwords(tokens: list) -> list:
    """Filter out stopword tokens."""
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def lemmatise_tokens(tokens: list) -> list:
    """Apply rule-based lemmatisation to each token."""
    return [lemmatise_word(t) for t in tokens]


def full_text_pipeline(text: str) -> tuple:
    """
    Run the complete NLP pipeline on a single post_text value.
    Returns (cleaned_text, tokens, filtered_tokens, lemmatised_tokens, final_text).
    """
    cleaned    = clean_text(text)
    tokens     = tokenise(cleaned)
    filtered   = remove_stopwords(tokens)
    lemmatised = lemmatise_tokens(filtered)
    final      = " ".join(lemmatised)
    return cleaned, tokens, filtered, lemmatised, final


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — LOAD & INSPECT
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("  STEP 1 — LOADING & INITIAL INSPECTION")
print("=" * 65)

df = pd.read_csv("Social_Media_Sentiment_Analysis_AI_Trends_2026.csv")

print(f"\n  Raw shape          : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Duplicate rows     : {df.duplicated().sum()}")
print(f"  Duplicate post_text: {df.duplicated(subset='post_text').sum()}")
print(f"\n  Null counts per column:")
null_counts = df.isnull().sum()
for col, n in null_counts.items():
    if n > 0:
        print(f"    {col:<25} {n:>5} nulls  ({n/len(df)*100:.1f}%)")
print(f"  (columns with 0 nulls not shown)")

print(f"\n  Sentiment distribution : {df['sentiment_label'].value_counts().to_dict()}")
print(f"  Platform distribution  : {df['platform'].value_counts().to_dict()}")
print(f"  Language codes         : {df['language'].unique().tolist()}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — HANDLE MISSING VALUES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 2 — HANDLING MISSING VALUES")
print("=" * 65)

# 'mentions' column: 1,328 nulls → fill with empty string (no mention is valid)
df["mentions"] = df["mentions"].fillna("")
print(f"  'mentions'  nulls filled with empty string.")

# Confirm no remaining nulls in columns used for modelling
critical_cols = ["post_text", "sentiment_label", "platform",
                 "emotion_label", "topic_category", "language",
                 "engagement_score", "toxicity_score", "sentiment_score"]
remaining = df[critical_cols].isnull().sum().sum()
print(f"  Remaining nulls in critical columns: {remaining}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — FIX DATA TYPES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 3 — FIXING DATA TYPES")
print("=" * 65)

df["posted_datetime"]   = pd.to_datetime(df["posted_datetime"], errors="coerce")
df["user_verified"]     = df["user_verified"].astype(bool)
df["is_trending_topic"] = df["is_trending_topic"].astype(bool)
df["sarcasm_detected"]  = df["sarcasm_detected"].astype(bool)
df["spam_flag"]         = df["spam_flag"].astype(bool)

# Derive time features (useful for model features)
df["hour"]      = df["posted_datetime"].dt.hour
df["month"]     = df["posted_datetime"].dt.month
df["year"]      = df["posted_datetime"].dt.year
df["dayofweek"] = df["posted_datetime"].dt.dayofweek   # 0=Mon … 6=Sun

print("  posted_datetime → datetime64")
print("  boolean columns confirmed: user_verified, is_trending_topic, sarcasm_detected, spam_flag")
print("  Derived: hour, month, year, dayofweek")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — DROP IRRELEVANT / LEAKY COLUMNS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 4 — DROPPING IRRELEVANT COLUMNS")
print("=" * 65)

# These columns are identifiers or leaky for a sentiment classifier
DROP_COLS = [
    "post_id",          # unique row identifier — no modelling value
    "user_id",          # unique user identifier
    "username",         # anonymised anyway
    "data_source_url",  # same URL per platform — no signal
    "day_of_week",      # replaced by numeric dayofweek
    "posted_datetime",  # replaced by hour/month/year/dayofweek
    "sentiment_score",  # direct numeric proxy of the target → leakage
]
df.drop(columns=DROP_COLS, inplace=True, errors="ignore")
print(f"  Dropped {len(DROP_COLS)} columns: {DROP_COLS}")
print(f"  Shape after drop: {df.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5–9 — TEXT PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEPS 5–9 — TEXT PREPROCESSING PIPELINE")
print("=" * 65)
print("  Running: clean → tokenise → stopword removal → lemmatise …")

results = df["post_text"].apply(full_text_pipeline)

df["text_cleaned"]     = results.apply(lambda x: x[0])   # step 5
df["tokens"]           = results.apply(lambda x: x[1])   # step 6 (raw tokens)
df["tokens_filtered"]  = results.apply(lambda x: x[2])   # step 7 (no stopwords)
df["tokens_lemmatised"]= results.apply(lambda x: x[3])   # step 8 (lemmatised)
df["text_final"]       = results.apply(lambda x: x[4])   # step 9 (model-ready)

# Token statistics
avg_raw  = df["tokens"].apply(len).mean()
avg_filt = df["tokens_filtered"].apply(len).mean()
avg_lem  = df["tokens_lemmatised"].apply(len).mean()
vocab_before = len(set(t for toks in df["tokens"] for t in toks))
vocab_after  = len(set(t for toks in df["tokens_lemmatised"] for t in toks))

print(f"\n  Avg tokens (raw)         : {avg_raw:.1f}")
print(f"  Avg tokens (after filter): {avg_filt:.1f}")
print(f"  Avg tokens (lemmatised)  : {avg_lem:.1f}")
print(f"  Vocabulary before        : {vocab_before:,} unique words")
print(f"  Vocabulary after         : {vocab_after:,} unique words")
print(f"  Vocabulary reduction     : {(1 - vocab_after/vocab_before)*100:.1f}%")

# Show 3 sample transformations
print("\n  Sample transformations (3 rows):")
print(f"  {'Original':<45} {'Cleaned':<45} {'Final (lemmatised)'}")
print(f"  {'-'*140}")
for _, row in df[["post_text", "text_cleaned", "text_final"]].head(3).iterrows():
    print(f"  {row['post_text']:<45} {row['text_cleaned']:<45} {row['text_final']}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 10 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 10 — FEATURE ENGINEERING")
print("=" * 65)

# 10a — Text-derived features
df["token_count"]        = df["tokens_filtered"].apply(len)
df["avg_word_length"]    = df["tokens_filtered"].apply(
    lambda toks: np.mean([len(t) for t in toks]) if toks else 0
)
df["exclamation_count"]  = df["post_text"].str.count(r"!")
df["question_count"]     = df["post_text"].str.count(r"\?")
df["uppercase_ratio"]    = df["post_text"].apply(
    lambda t: sum(1 for c in str(t) if c.isupper()) / max(len(str(t)), 1)
)
df["has_mention"]        = df["mentions"].apply(lambda m: 1 if str(m).startswith("@") else 0)
df["hashtag_count"]      = df["hashtags"].str.count(",") + 1   # comma-separated list

print("  Text-derived features added:")
print("    token_count, avg_word_length, exclamation_count,")
print("    question_count, uppercase_ratio, has_mention, hashtag_count")

# 10b — TF-IDF (top 500 features, unigrams + bigrams)
print("\n  Building TF-IDF matrix  (max_features=500, ngram_range=(1,2)) …")
tfidf = TfidfVectorizer(
    max_features=500,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,     # apply log(1+tf) — reduces impact of very frequent terms
    strip_accents="unicode",
    analyzer="word",
)
tfidf_matrix = tfidf.fit_transform(df["text_final"])
tfidf_df     = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=[f"tfidf_{f}" for f in tfidf.get_feature_names_out()]
)
print(f"  TF-IDF matrix shape: {tfidf_df.shape[0]} rows × {tfidf_df.shape[1]} features")
print(f"  Top 10 TF-IDF features: {tfidf.get_feature_names_out()[:10].tolist()}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 11 — LABEL ENCODING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 11 — LABEL ENCODING")
print("=" * 65)

ENCODE_COLS = {
    "sentiment_label": None,    # primary target
    "emotion_label":   None,
    "topic_category":  None,
    "platform":        None,
    "language":        None,
}

encoders = {}
encoding_log = []

for col in ENCODE_COLS:
    le = LabelEncoder()
    encoded_col = col + "_encoded"
    df[encoded_col] = le.fit_transform(df[col])
    encoders[col]   = le
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    encoding_log.append((col, mapping))
    print(f"  {col:<20} → {encoded_col:<28} mapping: {mapping}")

# Boolean columns — convert to 0/1 int for model compatibility
BOOL_COLS = ["user_verified", "is_trending_topic", "sarcasm_detected", "spam_flag"]
for col in BOOL_COLS:
    df[col + "_int"] = df[col].astype(int)
print(f"\n  Boolean → int columns: {[c+'_int' for c in BOOL_COLS]}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 12 — NUMERIC FEATURE SCALING  (Min-Max)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 12 — NUMERIC FEATURE SCALING  (Min-Max Normalisation)")
print("=" * 65)

SCALE_COLS = [
    "user_followers_count",
    "post_length",
    "like_count",
    "comment_count",
    "share_count",
    "engagement_score",
    "toxicity_score",
    "token_count",
    "avg_word_length",
    "hashtag_count",
]

scaler = MinMaxScaler()
scaled_values = scaler.fit_transform(df[SCALE_COLS])
scaled_df     = pd.DataFrame(
    scaled_values,
    columns=[c + "_scaled" for c in SCALE_COLS],
    index=df.index
)
df = pd.concat([df, scaled_df], axis=1)

print(f"  Scaled {len(SCALE_COLS)} numeric columns  →  [col]_scaled")
for col in SCALE_COLS:
    orig_range  = f"{df[col].min():.1f} – {df[col].max():.1f}"
    scaled_range= f"{scaled_df[col+'_scaled'].min():.3f} – {scaled_df[col+'_scaled'].max():.3f}"
    print(f"    {col:<28} raw: {orig_range:<25} scaled: {scaled_range}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 13 — SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 13 — SAVING OUTPUTS")
print("=" * 65)

# 13a — Full preprocessed dataframe (drop intermediate list columns)
df_save = df.drop(columns=["tokens", "tokens_filtered", "tokens_lemmatised"],
                  errors="ignore")
df_save.to_csv("preprocessed_data.csv", index=False)
print(f"  preprocessed_data.csv  saved  →  {df_save.shape[0]} rows × {df_save.shape[1]} cols")

# 13b — TF-IDF matrix only
tfidf_df.to_csv("tfidf_matrix.csv", index=False)
print(f"  tfidf_matrix.csv       saved  →  {tfidf_df.shape[0]} rows × {tfidf_df.shape[1]} cols")

# 13c — Label encoder reference
with open("label_encoders_info.txt", "w") as f:
    f.write("LABEL ENCODER MAPPINGS\n")
    f.write("=" * 50 + "\n\n")
    for col, mapping in encoding_log:
        f.write(f"Column: {col}\n")
        for cls, idx in mapping.items():
            f.write(f"  {idx}  ->  {cls}\n")
        f.write("\n")
    f.write("\nSCALED COLUMNS (Min-Max, range 0–1)\n")
    f.write("=" * 50 + "\n")
    for col in SCALE_COLS:
        f.write(f"  {col}\n")
print(f"  label_encoders_info.txt saved")

joblib.dump(scaler, "scaler.pkl")
joblib.dump(tfidf, "tfidf.pkl")
joblib.dump(encoders, "encoders.pkl")
print("  scaler.pkl, tfidf.pkl, and encoders.pkl saved via joblib")


# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  PREPROCESSING COMPLETE — FINAL SUMMARY")
print("=" * 65)

print(f"""
  Raw dataset          : 2,200 rows × 27 columns
  After preprocessing  : {df_save.shape[0]} rows × {df_save.shape[1]} columns

  ── Text Pipeline ──────────────────────────────────────────
  ✓  Lowercasing
  ✓  URL removal
  ✓  @mention removal
  ✓  #hashtag removal
  ✓  Punctuation & digit stripping
  ✓  Stopword removal  ({len(STOPWORDS)} words)
  ✓  Rule-based lemmatisation
  ✓  Stored in: text_cleaned, text_final

  ── Feature Engineering ────────────────────────────────────
  ✓  TF-IDF matrix        500 features  (unigram + bigram)
  ✓  token_count, avg_word_length
  ✓  exclamation_count, question_count
  ✓  uppercase_ratio, has_mention, hashtag_count

  ── Encoding ───────────────────────────────────────────────
  ✓  Label-encoded: sentiment_label, emotion_label,
                    topic_category, platform, language
  ✓  Boolean → int: user_verified, is_trending_topic,
                     sarcasm_detected, spam_flag

  ── Scaling (Min-Max 0–1) ───────────────────────────────────
  ✓  {len(SCALE_COLS)} numeric columns scaled

  ── Output Files ───────────────────────────────────────────
  ✓  preprocessed_data.csv
  ✓  tfidf_matrix.csv
  ✓  label_encoders_info.txt

  Target column for model : sentiment_label_encoded
    0 → Negative  |  1 → Neutral  |  2 → Positive
""")
