from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import re
import os

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

# ==========================================
# NLP PIPELINE LOGIC (Copied from preprocessing)
# ==========================================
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
    if word in LEMMA_EXCEPTIONS: return LEMMA_EXCEPTIONS[word]
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        if stem.endswith(stem[-1]) and len(stem) > 3: stem = stem[:-1]
        elif not stem.endswith("e"): stem = stem + "e"
        if len(stem) >= 3 and re.match(r"^[a-z]+$", stem): return stem
        return word[:-3] if len(word[:-3]) >= 3 else word
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if stem.endswith(stem[-1]) and len(stem) > 3: stem = stem[:-1]
        if len(stem) >= 3: return stem
        return word[:-1]
    if word.endswith("ly") and len(word) > 4: return word[:-2]
    if word.endswith("tion") and len(word) > 6: return word[:-4] + "e"
    if word.endswith("sion") and len(word) > 6: return word[:-4] + "d"
    if word.endswith("ness") and len(word) > 6: return word[:-4]
    if word.endswith("er") and len(word) > 4: return word[:-2]
    if word.endswith("est") and len(word) > 5: return word[:-3]
    if word.endswith("ies") and len(word) > 4: return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4: return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3: return word[:-1]
    return word

def clean_text(text: str) -> str:
    if pd.isna(text): return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def full_text_pipeline(text: str) -> tuple:
    cleaned = clean_text(text)
    tokens = cleaned.split()
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    lemmatised = [lemmatise_word(t) for t in filtered]
    return cleaned, tokens, filtered, lemmatised, " ".join(lemmatised)


# ==========================================
# FLASK ENDPOINTS
# ==========================================

# Make sure we load when needed, not globally if not present
model = None
scaler = None
tfidf = None
encoders = None
feature_names = None

def load_artifacts():
    global model, scaler, tfidf, encoders, feature_names
    model = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    tfidf = joblib.load('tfidf.pkl')
    encoders = joblib.load('encoders.pkl')
    feature_names = joblib.load('feature_names.pkl')

@app.route('/')
def serve_index():
    return app.send_static_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        load_artifacts()
        
    data = request.json
    post_text = data.get('post_text', '')
    
    # NLP
    cleaned, tokens, filtered, lemmatised, final_text = full_text_pipeline(post_text)
    token_count = len(filtered)
    avg_word_length = np.mean([len(t) for t in filtered]) if filtered else 0
    exclamation_count = post_text.count('!')
    question_count = post_text.count('?')
    uppercase_ratio = sum(1 for c in str(post_text) if c.isupper()) / max(len(str(post_text)), 1)
    
    hashtags = data.get('hashtags', '')
    hashtag_count = str(hashtags).count(',') + 1 if hashtags else 0
    
    # Numeric features
    raw_inputs = {
        'user_followers_count': int(data.get('user_followers_count', 100)),
        'post_length': len(post_text),
        'like_count': int(data.get('like_count', 10)),
        'comment_count': int(data.get('comment_count', 0)),
        'share_count': int(data.get('share_count', 0)),
        'engagement_score': float(data.get('engagement_score', 0.5)),
        'toxicity_score': float(data.get('toxicity_score', 0.0)),
        'token_count': token_count,
        'avg_word_length': avg_word_length,
        'hashtag_count': hashtag_count
    }
    
    scale_cols = ['user_followers_count', 'post_length', 'like_count', 'comment_count', 'share_count', 
                  'engagement_score', 'toxicity_score', 'token_count', 'avg_word_length', 'hashtag_count']
    
    raw_df = pd.DataFrame([raw_inputs])
    scaled_values = scaler.transform(raw_df[scale_cols])
    scaled_dict = {f"{col}_scaled": val for col, val in zip(scale_cols, scaled_values[0])}
    
    # Categorical
    encoded_dict = {}
    def safe_encode(col_name, val):
        le = encoders.get(col_name)
        if le:
            try: return le.transform([val])[0]
            except ValueError: return 0
        return 0
        
    encoded_dict['platform_encoded'] = safe_encode('platform', data.get('platform', 'Twitter'))
    encoded_dict['language_encoded'] = safe_encode('language', data.get('language', 'en'))
    encoded_dict['topic_category_encoded'] = safe_encode('topic_category', data.get('topic_category', 'Technology'))
    
    encoded_dict['user_verified_int'] = 1 if data.get('user_verified') else 0
    encoded_dict['is_trending_topic_int'] = 1 if data.get('is_trending_topic') else 0
    encoded_dict['sarcasm_detected_int'] = 1 if data.get('sarcasm_detected') else 0
    encoded_dict['spam_flag_int'] = 1 if data.get('spam_flag') else 0
    
    encoded_dict['hour'] = int(data.get('hour', 12))
    encoded_dict['month'] = int(data.get('month', 1))
    encoded_dict['year'] = int(data.get('year', 2026))
    encoded_dict['dayofweek'] = int(data.get('dayofweek', 0))
    encoded_dict['exclamation_count'] = exclamation_count
    encoded_dict['question_count'] = question_count
    encoded_dict['uppercase_ratio'] = uppercase_ratio
    encoded_dict['has_mention'] = 1 if str(data.get('mentions', '')).startswith('@') else 0
    
    final_tabular = {**scaled_dict, **encoded_dict}
    
    # TFIDF
    tfidf_vector = tfidf.transform([final_text]).toarray()[0]
    tfidf_feature_names = [f"tfidf_{f}" for f in tfidf.get_feature_names_out()]
    tfidf_dict = dict(zip(tfidf_feature_names, tfidf_vector))
    
    all_features = {**final_tabular, **tfidf_dict}
    
    try:
        final_df = pd.DataFrame([all_features])[feature_names]
    except KeyError as e:
        return jsonify({"error": f"Missing features: {str(e)}"}), 500
        
    pred_enc = model.predict(final_df)[0]
    sentiment = encoders.get('sentiment_label').inverse_transform([pred_enc])[0] if encoders.get('sentiment_label') else str(pred_enc)
    
    # Calculate probability if possible
    probs = None
    if hasattr(model, "predict_proba"):
        prob_arr = model.predict_proba(final_df)[0]
        # map to dictionary
        classes = encoders.get('sentiment_label').classes_ if encoders.get('sentiment_label') else range(len(prob_arr))
        probs = {str(c): float(p) for c, p in zip(classes, prob_arr)}
        
    return jsonify({
        "sentiment": sentiment,
        "processed_text": final_text,
        "probabilities": probs
    })

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    if model is None:
        load_artifacts()
        
    if 'csv_file' not in request.files:
        return jsonify({"error": "No CSV file provided"}), 400
        
    file = request.files['csv_file']
    if file.filename == '':
        return jsonify({"error": "Empty file name"}), 400
        
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({"error": f"Invalid CSV file: {str(e)}"}), 400
        
    # Find a column for the text
    text_col = None
    if 'post_text' in df.columns:
        text_col = 'post_text'
    else:
        for col in ['text', 'tweet', 'content', 'message', 'review', 'Post']:
            if col in df.columns:
                text_col = col
                break
            # Check case-insensitive
            if col.lower() in [c.lower() for c in df.columns]:
                text_col = next(c for c in df.columns if c.lower() == col.lower())
                break
        
        if not text_col:
            for col in df.columns:
                if df[col].dtype == object or df[col].dtype.name == 'string':
                    text_col = col
                    break
                    
    if not text_col:
        return jsonify({"error": "Could not find a text column in the CSV. Please ensure there is a column with text."}), 400
        
    if text_col != 'post_text':
        df['post_text'] = df[text_col]
        
    # We will process each row
    sentiments = []
    
    # We can batch process the text
    cleaned_texts = []
    tokens_list = []
    filtered_list = []
    lemmatised_list = []
    final_texts = []
    
    for text in df['post_text']:
        c, t, f, l, ft = full_text_pipeline(text)
        filtered_list.append(f)
        final_texts.append(ft)
        
    # Text derived
    df['token_count'] = [len(f) for f in filtered_list]
    df['avg_word_length'] = [np.mean([len(t) for t in f]) if f else 0 for f in filtered_list]
    df['exclamation_count'] = df['post_text'].astype(str).str.count('!')
    df['question_count'] = df['post_text'].astype(str).str.count(r'\?')
    df['uppercase_ratio'] = df['post_text'].apply(lambda t: sum(1 for c in str(t) if c.isupper()) / max(len(str(t)), 1))
    
    df['hashtags'] = df.get('hashtags', '')
    df['hashtag_count'] = df['hashtags'].astype(str).str.count(',') + 1
    df.loc[df['hashtags'] == '', 'hashtag_count'] = 0
    
    df['mentions'] = df.get('mentions', '')
    df['has_mention'] = df['mentions'].astype(str).apply(lambda x: 1 if str(x).startswith('@') else 0)
    
    # Fallbacks for missing columns
    cols_defaults = {
        'user_followers_count': 100, 'like_count': 10, 'comment_count': 0, 'share_count': 0,
        'engagement_score': 0.5, 'toxicity_score': 0.0,
        'platform': 'Twitter', 'language': 'en', 'topic_category': 'Technology',
        'user_verified': False, 'is_trending_topic': False, 'sarcasm_detected': False, 'spam_flag': False,
        'hour': 12, 'month': 1, 'year': 2026, 'dayofweek': 0
    }
    for col, default in cols_defaults.items():
        if col not in df.columns:
            df[col] = default
            
    df['post_length'] = df['post_text'].astype(str).apply(len)
    
    # Scale
    scale_cols = ['user_followers_count', 'post_length', 'like_count', 'comment_count', 'share_count', 
                  'engagement_score', 'toxicity_score', 'token_count', 'avg_word_length', 'hashtag_count']
    scaled_values = scaler.transform(df[scale_cols])
    scaled_df = pd.DataFrame(scaled_values, columns=[f"{c}_scaled" for c in scale_cols])
    
    # Encode
    encoded_cols = {}
    for col in ['platform', 'language', 'topic_category']:
        le = encoders.get(col)
        encoded_col_name = f"{col}_encoded"
        if le:
            # handle unseen values safely using a map and fallback
            known_classes = set(le.classes_)
            safe_vals = df[col].apply(lambda x: x if x in known_classes else le.classes_[0])
            encoded_cols[encoded_col_name] = le.transform(safe_vals)
        else:
            encoded_cols[encoded_col_name] = [0] * len(df)
            
    encoded_df = pd.DataFrame(encoded_cols)
    
    # Int booleans
    bool_df = pd.DataFrame({
        'user_verified_int': df['user_verified'].astype(int),
        'is_trending_topic_int': df['is_trending_topic'].astype(int),
        'sarcasm_detected_int': df['sarcasm_detected'].astype(int),
        'spam_flag_int': df['spam_flag'].astype(int)
    })
    
    # Date time
    dt_df = df[['hour', 'month', 'year', 'dayofweek', 'exclamation_count', 'question_count', 'uppercase_ratio', 'has_mention']].copy()
    
    # TFIDF
    tfidf_matrix = tfidf.transform(final_texts).toarray()
    tfidf_feature_names = [f"tfidf_{f}" for f in tfidf.get_feature_names_out()]
    tfidf_df = pd.DataFrame(tfidf_matrix, columns=tfidf_feature_names)
    
    # Concatenate all
    final_tabular = pd.concat([scaled_df, encoded_df, bool_df, dt_df], axis=1)
    final_all = pd.concat([final_tabular, tfidf_df], axis=1)
    
    # Select columns
    try:
        final_all = final_all[feature_names]
    except KeyError as e:
        return jsonify({"error": f"Missing features during batch processing: {str(e)}"}), 500
        
    # Predict
    predictions = model.predict(final_all)
    
    sentiment_le = encoders.get('sentiment_label')
    if sentiment_le:
        predicted_labels = sentiment_le.inverse_transform(predictions)
    else:
        predicted_labels = [str(p) for p in predictions]
        
    # Aggregate
    from collections import Counter
    counts = Counter(predicted_labels)
    
    return jsonify({
        "total": len(df),
        "counts": dict(counts)
    })

if __name__ == '__main__':
    if not os.path.exists('static'):
        os.makedirs('static')
    app.run(debug=True, port=5000)
