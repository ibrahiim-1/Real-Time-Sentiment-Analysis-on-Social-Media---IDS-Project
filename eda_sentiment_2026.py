# =============================================================================
#  EDA SCRIPT — Social Media Sentiment Analysis & AI Trends 2026
#  Project    : Real-Time Sentiment Analysis on Social Media
#  Team       : Muhammad Ibrahim | Wajhi Ur Rehman | Muhammad Zohaib Malik
#  Course     : CSC487 — Bahria University Islamabad | Spring 2026
#  Supervisor : Ms. Iqra Javed
#  Dataset    : Social_Media_Sentiment_Analysis_AI_Trends_2026.csv
#               2,200 rows × 27 columns
# =============================================================================

import pandas as pd
import numpy as np
from wordcloud import WordCloud
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS (kept from original)
# ─────────────────────────────────────────────────────────────────────────────
SENT_PAL  = {"Positive": "#4ade80", "Negative": "#f87171", "Neutral": "#60a5fa"}
PLAT_PAL  = {"YouTube": "#ff4e45", "Twitter": "#1d9bf0", "Reddit": "#ff6314"}
EMOT_PAL  = {"Happy": "#4ade80", "Sad": "#60a5fa", "Angry": "#f87171",
             "Fear": "#c084fc", "Neutral": "#94a3b8"}
TOPIC_PAL = ["#f59e0b","#34d399","#818cf8","#f472b6","#38bdf8","#fb923c","#a3e635"]
DAY_ORDER = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

STOPWORDS = {
    "the","a","an","is","it","to","and","of","in","my","i","for","that",
    "this","was","are","on","with","so","just","at","be","we","but","me",
    "you","have","had","not","as","do","from","he","she","they","out","all",
    "up","by","if","its","your","our","can","will","has","been","no","or",
    "about","would","what","some","there","their","am","very","get","got",
    "its","im","dont","cant","wont","its","rt","via","like","really",
}

def divider(char="─", width=65):
    print(char * width)

def section_header(title):
    print()
    print("=" * 65)
    print(f"  {title}")
    print("=" * 65)

def print_table(headers, rows, col_widths=None):
    if col_widths is None:
        col_widths = [max(len(str(h)), max(len(str(r[i])) for r in rows)) + 2
                      for i, h in enumerate(headers)]
    header_row = "  " + "".join(str(h).ljust(w) for h, w in zip(headers, col_widths))
    print(header_row)
    print("  " + "".join("-" * w for w in col_widths))
    for row in rows:
        print("  " + "".join(str(v).ljust(w) for v, w in zip(row, col_widths)))

def bar_chart(labels, values, max_bar=40, unit="", title="", color_char="█"):
    if title:
        print(f"\n  {title}")
        divider("─", 65)
    max_val = max(values) if max(values) > 0 else 1
    for lbl, val in zip(labels, values):
        bar_len = int((val / max_val) * max_bar)
        bar = color_char * bar_len
        print(f"  {str(lbl):<22} {bar:<{max_bar}} {val}{unit}")

def hbar_chart(labels, values, max_bar=35, fmt="{}", title=""):
    if title:
        print(f"\n  {title}")
        divider("─", 65)
    max_val = max(values) if max(values) > 0 else 1
    for lbl, val in zip(labels, values):
        bar_len = int((val / max_val) * max_bar)
        bar = "█" * bar_len
        print(f"  {str(lbl):<26} {bar:<{max_bar}} {fmt.format(val)}")

def stacked_bar(labels, cat_values_dict, title="", width=40):
    """Print a text-based stacked percentage bar."""
    if title:
        print(f"\n  {title}")
        divider("─", 65)
    cats = list(cat_values_dict.keys())
    chars = ["█", "▓", "░"]
    for lbl in labels:
        total = sum(cat_values_dict[c].get(lbl, 0) for c in cats)
        if total == 0:
            continue
        bar = ""
        pct_parts = []
        for i, cat in enumerate(cats):
            val = cat_values_dict[cat].get(lbl, 0)
            pct = val / total * 100
            seg_len = int(pct / 100 * width)
            bar += chars[i % len(chars)] * seg_len
            pct_parts.append(f"{cat}: {pct:.1f}%")
        print(f"  {str(lbl):<10} |{bar:<{width}}| {' | '.join(pct_parts)}")

def crosstab_print(ct, title=""):
    if title:
        print(f"\n  {title}")
        divider("─", 65)
    cols = list(ct.columns)
    col_w = 14
    header = f"  {'':20}" + "".join(str(c).ljust(col_w) for c in cols)
    print(header)
    print("  " + "-" * (20 + col_w * len(cols)))
    for idx, row in ct.iterrows():
        line = f"  {str(idx):<20}" + "".join(str(row[c]).ljust(col_w) for c in cols)
        print(line)

def corr_print(corr, title=""):
    if title:
        print(f"\n  {title}")
        divider("─", 65)
    cols = list(corr.columns)
    short = [c[:8] for c in cols]
    col_w = 9
    header = f"  {'':14}" + "".join(s.ljust(col_w) for s in short)
    print(header)
    print("  " + "-" * (14 + col_w * len(cols)))
    for i, (idx, row) in enumerate(corr.iterrows()):
        line = f"  {str(idx[:14]):<14}"
        for j, c in enumerate(cols):
            if j < i:
                val = f"{row[c]:.2f}"
            else:
                val = "   —  "
            line += val.ljust(col_w)
        print(line)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD & PREPARE
# ─────────────────────────────────────────────────────────────────────────────
section_header("SECTION 1 — LOADING & INITIAL INSPECTION")

df = pd.read_csv("Social_Media_Sentiment_Analysis_AI_Trends_2026.csv")
df["posted_datetime"] = pd.to_datetime(df["posted_datetime"], errors="coerce")
df["hour"]  = df["posted_datetime"].dt.hour
df["month"] = df["posted_datetime"].dt.month
df["year"]  = df["posted_datetime"].dt.year
df["day_of_week"] = pd.Categorical(df["day_of_week"], categories=DAY_ORDER, ordered=True)

# Derived features
df["total_engagement"] = df["like_count"] + df["comment_count"] + df["share_count"]
df["engagement_tier"]  = pd.cut(df["engagement_score"],
                                bins=[0,.33,.66,1.01],
                                labels=["Low","Medium","High"])

print(f"\n  Rows × Columns : {df.shape[0]} × {df.shape[1]}")
print(f"\n  {'Column':<25} {'Dtype':<15} {'Nulls':>6}")
print(f"  {'-'*48}")
for col in df.columns:
    nulls = df[col].isnull().sum()
    print(f"  {col:<25} {str(df[col].dtype):<15} {nulls:>6}")

print(f"\n  Duplicate rows : {df.duplicated().sum()}")
print(f"\nNumeric Summary:")
print(df[["user_followers_count","post_length","like_count","comment_count",
          "share_count","engagement_score","sentiment_score","toxicity_score"]
         ].describe().round(3).to_string())

print(f"\n  Sentiment distribution : {df['sentiment_label'].value_counts().to_dict()}")
print(f"  Platform distribution  : {df['platform'].value_counts().to_dict()}")
print(f"  Emotion distribution   : {df['emotion_label'].value_counts().to_dict()}")
print(f"  Topic distribution     : {df['topic_category'].value_counts().to_dict()}")
print(f"  Sarcasm detected       : {df['sarcasm_detected'].sum()} / {len(df)}")
print(f"  Spam flagged           : {df['spam_flag'].sum()} / {len(df)}")
print(f"  Verified users         : {df['user_verified'].sum()} / {len(df)}")
print(f"  Trending posts         : {df['is_trending_topic'].sum()} / {len(df)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  FIGURE 1 — CORE DISTRIBUTION DASHBOARD  (3 × 3)
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 1 — Core Distribution Dashboard")
print("  Sentiment, Platform, Emotion, Topic, Language and Boolean flags\n")

# A — Sentiment
sc = df["sentiment_label"].value_counts()
total = sc.sum()
bar_chart(sc.index, sc.values, title="A) Sentiment Distribution")
for lbl, val in sc.items():
    print(f"     → {lbl}: {val} posts ({val/total*100:.1f}%)")

# B — Platform
pc = df["platform"].value_counts()
bar_chart(pc.index, pc.values, title="\nB) Posts per Platform")

# C — Emotion
ec = df["emotion_label"].value_counts()
hbar_chart(ec.index, ec.values, title="C) Emotion Label Distribution")

# D — Topic category
tc = df["topic_category"].value_counts()
bar_chart(tc.index, tc.values, title="\nD) Topic Category Distribution")

# E — Language distribution
lc = df["language"].value_counts()
lang_full = {"en":"English","es":"Spanish","fr":"French","de":"German","ur":"Urdu"}
labels = [lang_full.get(l, l) for l in lc.index]
bar_chart(labels, lc.values, title="\nE) Language Distribution")

# F — Day of Week
dc = df["day_of_week"].value_counts().reindex(DAY_ORDER)
bar_chart(dc.index, dc.values, title="\nF) Post Volume by Day of Week")

# G — Boolean flags
flags = {
    "Verified":  df["user_verified"].sum(),
    "Trending":  df["is_trending_topic"].sum(),
    "Sarcasm":   df["sarcasm_detected"].sum(),
    "Spam":      df["spam_flag"].sum(),
}
bar_chart(list(flags.keys()), list(flags.values()), title="\nG) Boolean Flag Counts")

# H — User location (top 6)
loc_c = df["user_location"].value_counts().head(6)
hbar_chart(loc_c.index, loc_c.values, title="H) Top 6 User Locations")

# I — Engagement tier
et = df["engagement_tier"].value_counts()
total_et = et.sum()
print(f"\n  I) Engagement Tier (Low / Medium / High)")
divider("─", 65)
for lbl, val in et.items():
    print(f"     {lbl:<10}: {val:>5}  ({val/total_et*100:.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  FIGURE 2 — SENTIMENT DEEP-DIVE  (5 panels)
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 2 — Sentiment Deep-Dive")
print("  Sentiment across platforms, topics, days, emotions, and score distributions\n")

# A — Sentiment × Platform grouped bar
cp = pd.crosstab(df["platform"], df["sentiment_label"])
crosstab_print(cp, "A) Sentiment by Platform  (counts)")

# B — Sentiment × Topic heatmap
ct = pd.crosstab(df["topic_category"], df["sentiment_label"])
crosstab_print(ct, "B) Sentiment × Topic Heatmap  (counts)")

# C — Sentiment score distribution (KDE stats)
print("\n  C) Sentiment Score Stats by Label")
divider("─", 65)
print_table(
    ["Sentiment", "Mean", "Std", "Min", "Median", "Max"],
    [
        (s,
         f"{df[df['sentiment_label']==s]['sentiment_score'].mean():.4f}",
         f"{df[df['sentiment_label']==s]['sentiment_score'].std():.4f}",
         f"{df[df['sentiment_label']==s]['sentiment_score'].min():.4f}",
         f"{df[df['sentiment_label']==s]['sentiment_score'].median():.4f}",
         f"{df[df['sentiment_label']==s]['sentiment_score'].max():.4f}")
        for s in ["Positive","Negative","Neutral"]
    ],
    col_widths=[14, 10, 10, 10, 10, 10]
)

# D — Sentiment × Day stacked bar
cd = pd.crosstab(df["day_of_week"], df["sentiment_label"]).reindex(DAY_ORDER)
cd_pct = cd.div(cd.sum(axis=1), axis=0) * 100
stacked_bar(
    DAY_ORDER,
    {s: cd_pct[s].to_dict() for s in ["Positive","Negative","Neutral"] if s in cd_pct.columns},
    title="D) Sentiment Share by Day of Week  (%)"
)

# E — Sentiment × Emotion heatmap
ce = pd.crosstab(df["emotion_label"], df["sentiment_label"])
crosstab_print(ce, "E) Emotion × Sentiment Heatmap  (counts)")

# F — Sentiment score boxplot by platform
print("\n  F) Sentiment Score by Platform  (descriptive stats)")
divider("─", 65)
for plat in df["platform"].unique():
    sub = df[df["platform"]==plat]["sentiment_score"]
    print(f"  {plat:<12}  mean={sub.mean():.4f}  std={sub.std():.4f}  "
          f"min={sub.min():.4f}  Q1={sub.quantile(.25):.4f}  "
          f"median={sub.median():.4f}  Q3={sub.quantile(.75):.4f}  max={sub.max():.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  FIGURE 3 — ENGAGEMENT ANALYSIS  (5 panels)
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 3 — Engagement Analysis")
print("  Likes, comments, shares, and engagement score across sentiment, platform and topic\n")

# A — Violin: engagement_score by sentiment
print("  A) Engagement Score by Sentiment  (descriptive stats)")
divider("─", 65)
for s in ["Positive","Negative","Neutral"]:
    sub = df[df["sentiment_label"]==s]["engagement_score"]
    print(f"  {s:<12}  mean={sub.mean():.4f}  std={sub.std():.4f}  "
          f"min={sub.min():.4f}  median={sub.median():.4f}  max={sub.max():.4f}")

# B — Avg like/comment/share by platform
eng_p = df.groupby("platform")[["like_count","comment_count","share_count"]].mean()
print(f"\n  B) Avg Likes / Comments / Shares by Platform")
divider("─", 65)
print_table(
    ["Platform","Avg Likes","Avg Comments","Avg Shares"],
    [(plat, f"{row['like_count']:.2f}", f"{row['comment_count']:.2f}", f"{row['share_count']:.2f}")
     for plat, row in eng_p.iterrows()],
    col_widths=[14, 14, 16, 14]
)

# C — Scatter: sentiment_score vs engagement_score (correlation)
print(f"\n  C) Sentiment Score vs Engagement Score  (Pearson correlation by sentiment)")
divider("─", 65)
for s in ["Positive","Negative","Neutral"]:
    sub = df[df["sentiment_label"]==s]
    r = sub["sentiment_score"].corr(sub["engagement_score"])
    print(f"  {s:<12}  r = {r:.4f}")
overall_r = df["sentiment_score"].corr(df["engagement_score"])
print(f"  {'Overall':<12}  r = {overall_r:.4f}")

# D — Avg engagement_score by topic
eng_t = df.groupby("topic_category")["engagement_score"].mean().sort_values()
hbar_chart(eng_t.index, eng_t.values, fmt="{:.4f}", title="D) Avg Engagement Score by Topic")

# E — Engagement by verified vs non-verified
ver_eng = df.groupby("user_verified")[["like_count","comment_count","share_count"]].mean()
ver_eng.index = ["Not Verified","Verified"]
print(f"\n  E) Avg Engagement: Verified vs Non-Verified")
divider("─", 65)
print_table(
    ["User Type","Avg Likes","Avg Comments","Avg Shares"],
    [(idx, f"{row['like_count']:.2f}", f"{row['comment_count']:.2f}", f"{row['share_count']:.2f}")
     for idx, row in ver_eng.iterrows()],
    col_widths=[16, 14, 16, 14]
)

# F — Followers vs engagement_score scatter (correlation)
print(f"\n  F) Followers vs Engagement Score  (Pearson correlation by sentiment)")
divider("─", 65)
for s in ["Positive","Negative","Neutral"]:
    sub = df[df["sentiment_label"]==s]
    r = sub["user_followers_count"].corr(sub["engagement_score"])
    print(f"  {s:<12}  r = {r:.4f}")
overall_r2 = df["user_followers_count"].corr(df["engagement_score"])
print(f"  {'Overall':<12}  r = {overall_r2:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  FIGURE 4 — TOXICITY, SARCASM & SPAM  (5 panels)
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 4 — Toxicity, Sarcasm & Spam")
print("  How toxic content, sarcasm, and spam relate to sentiment, platforms and topics\n")

# A — Toxicity score distribution by sentiment
print("  A) Toxicity Score Density by Sentiment  (descriptive stats)")
divider("─", 65)
for s in ["Positive","Negative","Neutral"]:
    sub = df[df["sentiment_label"]==s]["toxicity_score"]
    print(f"  {s:<12}  mean={sub.mean():.4f}  std={sub.std():.4f}  "
          f"min={sub.min():.4f}  median={sub.median():.4f}  max={sub.max():.4f}")

# B — Toxicity violin by platform
print(f"\n  B) Toxicity Score by Platform  (descriptive stats)")
divider("─", 65)
for plat in df["platform"].unique():
    sub = df[df["platform"]==plat]["toxicity_score"]
    print(f"  {plat:<12}  mean={sub.mean():.4f}  std={sub.std():.4f}  "
          f"min={sub.min():.4f}  median={sub.median():.4f}  max={sub.max():.4f}")

# C — Sarcasm rate by sentiment (stacked bar)
sarc = pd.crosstab(df["sentiment_label"], df["sarcasm_detected"])
sarc.columns = ["No Sarcasm","Sarcasm"]
sarc_pct = sarc.div(sarc.sum(axis=1), axis=0) * 100
stacked_bar(
    list(sarc_pct.index),
    {col: sarc_pct[col].to_dict() for col in sarc_pct.columns},
    title="C) Sarcasm Rate by Sentiment  (%)"
)

# D — Spam flag rate by platform
spam = pd.crosstab(df["platform"], df["spam_flag"])
spam.columns = ["Not Spam","Spam"]
spam_pct = spam.div(spam.sum(axis=1), axis=0) * 100
stacked_bar(
    list(spam_pct.index),
    {col: spam_pct[col].to_dict() for col in spam_pct.columns},
    title="D) Spam Rate by Platform  (%)"
)

# E — Avg toxicity by topic
tox_t = df.groupby("topic_category")["toxicity_score"].mean().sort_values()
hbar_chart(tox_t.index, tox_t.values, fmt="{:.4f}", title="E) Avg Toxicity Score by Topic")

# F — Toxicity vs Engagement scatter
r_tox_eng = df["toxicity_score"].corr(df["engagement_score"])
z = np.polyfit(df["toxicity_score"], df["engagement_score"], 1)
print(f"\n  F) Toxicity vs Engagement Score")
divider("─", 65)
print(f"  Overall Pearson r         : {r_tox_eng:.4f}")
print(f"  Linear trend (slope)      : {z[0]:.6f}")
print(f"  Linear trend (intercept)  : {z[1]:.6f}")
for s in ["Positive","Negative","Neutral"]:
    sub = df[df["sentiment_label"]==s]
    r = sub["toxicity_score"].corr(sub["engagement_score"])
    print(f"  {s:<12}  r = {r:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  FIGURE 5 — TEMPORAL TRENDS  (hour + month + day heatmap)
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 5 — Temporal Trends")
print("  Post activity and sentiment patterns across hours, months, and days of the week\n")

hour_sent  = df.groupby(["hour","sentiment_label"]).size().unstack(fill_value=0)
month_sent = df.groupby(["month","sentiment_label"]).size().unstack(fill_value=0)
MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

# A — Hourly sentiment
print("  A) 24-Hour Sentiment Trend  (post count per hour)")
divider("─", 65)
header = f"  {'Hour':<8}" + "".join(s.ljust(12) for s in hour_sent.columns)
print(header)
print("  " + "-" * (8 + 12 * len(hour_sent.columns)))
for hr, row in hour_sent.iterrows():
    line = f"  {hr:02d}:00  " + "".join(str(row[c]).ljust(12) for c in hour_sent.columns)
    print(line)

# B — Monthly sentiment grouped bar
print(f"\n  B) Monthly Sentiment Distribution  (post count per month)")
divider("─", 65)
header = f"  {'Month':<8}" + "".join(s.ljust(12) for s in month_sent.columns)
print(header)
print("  " + "-" * (8 + 12 * len(month_sent.columns)))
for m, row in month_sent.iterrows():
    mname = MONTH_NAMES[m-1]
    line = f"  {mname:<8}" + "".join(str(row[c]).ljust(12) for c in month_sent.columns)
    print(line)

# C — Day × Platform heatmap
day_plat = pd.crosstab(df["day_of_week"], df["platform"]).reindex(DAY_ORDER)
crosstab_print(day_plat, "C) Day of Week × Platform  (post counts)")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  FIGURE 6 — WORD CLOUDS  (Positive / Negative / Neutral)
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 6 — Word Frequency Analysis  (replaces Word Clouds)")
print("  Most frequent words in Positive, Negative and Neutral posts\n")

WC_MAPS = {"Positive":"Greens","Negative":"Reds","Neutral":"Blues"}
for s in ["Positive","Negative","Neutral"]:
    text = " ".join(df[df["sentiment_label"]==s]["post_text"].dropna())
    # Re-use WordCloud's tokenisation to be consistent with original logic
    wc = WordCloud(width=750, height=500, background_color="#1a1d27",
                   colormap=WC_MAPS[s], stopwords=STOPWORDS,
                   max_words=120, prefer_horizontal=0.85,
                   collocations=False).generate(text)
    # Extract the word frequencies computed by WordCloud
    word_freqs = sorted(wc.words_.items(), key=lambda x: x[1], reverse=True)[:20]
    print(f"  {s} Posts — Top 20 Words")
    divider("─", 65)
    for rank, (word, freq) in enumerate(word_freqs, 1):
        bar_len = int(freq * 30)
        print(f"  {rank:>2}. {word:<20} {'█'*bar_len} ({freq:.4f})")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# 8.  FIGURE 7 — GEOGRAPHIC & USER ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 7 — Geographic & User Analysis")
print("  Post distribution, sentiment and engagement across countries and user types\n")

loc_top = df["user_location"].value_counts().head(6).index
df_loc  = df[df["user_location"].isin(loc_top)]

# A — Country post count
lc2 = df_loc["user_location"].value_counts()
hbar_chart(lc2.index, lc2.values, title="A) Post Count by Country")

# B — Country × Sentiment heatmap
loc_sent = pd.crosstab(df_loc["user_location"], df_loc["sentiment_label"])
crosstab_print(loc_sent, "B) Country × Sentiment Heatmap  (counts)")

# C — Avg engagement by country
eng_c = df_loc.groupby("user_location")["engagement_score"].mean().sort_values()
hbar_chart(eng_c.index, eng_c.values, fmt="{:.4f}", title="C) Avg Engagement Score by Country")

# D — Followers distribution (KDE stats) by verified
print(f"\n  D) Followers (K) — Verified vs Not Verified  (descriptive stats)")
divider("─", 65)
for v_bool, label in [(True,"Verified"),(False,"Not Verified")]:
    sub = df[df["user_verified"]==v_bool]["user_followers_count"] / 1000
    print(f"  {label:<15}  mean={sub.mean():.2f}K  std={sub.std():.2f}K  "
          f"min={sub.min():.2f}K  median={sub.median():.2f}K  max={sub.max():.2f}K")

# E — Verified × Platform grouped bar
ver_plat = pd.crosstab(df["platform"], df["user_verified"])
ver_plat.columns = ["Not Verified","Verified"]
crosstab_print(ver_plat, "E) Verified vs Non-Verified by Platform  (counts)")

# F — Trending vs non-trending engagement
trd = df.groupby("is_trending_topic")[["like_count","comment_count","share_count"]].mean()
trd.index = ["Not Trending","Trending"]
print(f"\n  F) Avg Engagement: Trending vs Not Trending")
divider("─", 65)
print_table(
    ["Status","Avg Likes","Avg Comments","Avg Shares"],
    [(idx, f"{row['like_count']:.2f}", f"{row['comment_count']:.2f}", f"{row['share_count']:.2f}")
     for idx, row in trd.iterrows()],
    col_widths=[16, 14, 16, 14]
)

# ─────────────────────────────────────────────────────────────────────────────
# 9.  FIGURE 8 — CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 8 — Correlation Heatmap")
print("  Pearson correlation among all numeric and encoded boolean features\n")

df["sent_num"]   = df["sentiment_label"].map({"Positive":1,"Neutral":0,"Negative":-1})
df["verified_n"] = df["user_verified"].astype(int)
df["trending_n"] = df["is_trending_topic"].astype(int)
df["sarcasm_n"]  = df["sarcasm_detected"].astype(int)
df["spam_n"]     = df["spam_flag"].astype(int)

num_cols = ["user_followers_count","post_length","like_count","comment_count",
            "share_count","engagement_score","sentiment_score","toxicity_score",
            "sent_num","verified_n","trending_n","sarcasm_n","spam_n"]
corr = df[num_cols].corr()

# Print lower triangle only (mirrors the masked heatmap in original)
corr_print(corr, "Full Correlation Matrix  (lower triangle, Pearson r)")

# Highlight strong correlations (|r| >= 0.3, excluding self)
print(f"\n  Notable correlations  |r| >= 0.30:")
divider("─", 65)
found = False
for i, col_a in enumerate(num_cols):
    for j, col_b in enumerate(num_cols):
        if j >= i:
            continue
        r = corr.loc[col_a, col_b]
        if abs(r) >= 0.30:
            direction = "positive" if r > 0 else "negative"
            print(f"  {col_a:<25} ↔  {col_b:<25}  r = {r:+.4f}  ({direction})")
            found = True
if not found:
    print("  No correlations found with |r| >= 0.30")

# ─────────────────────────────────────────────────────────────────────────────
# 10. FIGURE 9 — HASHTAG ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 9 — Hashtag Analysis")
print("  Most frequently used hashtags across all platforms and sentiments\n")

all_tags = []
for row in df["hashtags"].dropna():
    for t in str(row).split(","):
        t = t.strip().lower()
        if t.startswith("#"):
            all_tags.append(t)

tag_freq = Counter(all_tags)
top_tags = tag_freq.most_common(20)
t_names, t_counts = zip(*top_tags)

hbar_chart(t_names, list(t_counts), title="Top 20 Hashtags by Frequency")

# ─────────────────────────────────────────────────────────────────────────────
# 11. FIGURE 10 — MASTER SUMMARY DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
section_header("FIGURE 10 — Master Summary Dashboard")
print("  CSC487 | Bahria University Islamabad | Spring 2026")
print("  Ibrahim · Wajhi · Zohaib  |  Supervisor: Ms. Iqra Javed\n")

# ── KPI cards ──
kpis = [
    ("Total Posts",        f"{len(df):,}",                         ),
    ("Positive Posts",     f"{(df['sentiment_label']=='Positive').sum()} ({(df['sentiment_label']=='Positive').mean()*100:.1f}%)"),
    ("Avg Engagement",     f"{df['engagement_score'].mean():.3f}"  ),
    ("Avg Toxicity",       f"{df['toxicity_score'].mean():.3f}"    ),
]
print("  ┌─────────────────────────────────────────────────────────────┐")
print("  │                        KPI SUMMARY                         │")
print("  ├──────────────────────┬──────────────────────────────────────┤")
for label, val in kpis:
    print(f"  │ {label:<20} │ {val:<36} │")
print("  └──────────────────────┴──────────────────────────────────────┘")

# ── Sentiment / Platform / Emotion / Topic distributions ──
print()
for col_name, title, palette in [
    ("sentiment_label", "Sentiment Distribution", SENT_PAL),
    ("platform",        "Platform Distribution",  PLAT_PAL),
]:
    vc = df[col_name].value_counts()
    bar_chart(vc.index, vc.values, title=title)

ec2 = df["emotion_label"].value_counts()
hbar_chart(ec2.index, ec2.values, title="Emotion Distribution")

tc2 = df["topic_category"].value_counts()
bar_chart(tc2.index, tc2.values, title="\nTopic Distribution")

# ── Hourly trend summary ──
hour_sent2 = df.groupby(["hour","sentiment_label"]).size().unstack(fill_value=0)
print(f"\n  24-Hour Sentiment Trend  (post totals per hour)")
divider("─", 65)
header2 = f"  {'Hour':<8}" + "".join(s.ljust(12) for s in hour_sent2.columns)
print(header2)
print("  " + "-" * (8 + 12 * len(hour_sent2.columns)))
for hr, row in hour_sent2.iterrows():
    line = f"  {hr:02d}:00  " + "".join(str(row[c]).ljust(12) for c in hour_sent2.columns)
    print(line)

# ── Day of week bar ──
dc2 = df["day_of_week"].value_counts().reindex(DAY_ORDER)
bar_chart(dc2.index, dc2.values, title="\nPosts by Day of Week")

# ── Toxicity density (stats) ──
print(f"\n  Toxicity Score Density by Sentiment  (mean values)")
divider("─", 65)
for s in ["Positive","Negative","Neutral"]:
    mean_tox = df[df["sentiment_label"]==s]["toxicity_score"].mean()
    bar_len = int(mean_tox * 40)
    print(f"  {s:<12} {'█'*bar_len:<40} {mean_tox:.4f}")

# ── Platform × Sentiment heatmap ──
cp2 = pd.crosstab(df["platform"], df["sentiment_label"])
crosstab_print(cp2, "Platform × Sentiment  (counts)")

# ── Engagement by Sentiment ──
print(f"\n  Engagement Score by Sentiment  (mean values)")
divider("─", 65)
for s in ["Positive","Negative","Neutral"]:
    mean_eng = df[df["sentiment_label"]==s]["engagement_score"].mean()
    bar_len = int(mean_eng * 40)
    print(f"  {s:<12} {'█'*bar_len:<40} {mean_eng:.4f}")

# ── Sentiment Score vs Toxicity correlation ──
r_sent_tox = df["sentiment_score"].corr(df["toxicity_score"])
print(f"\n  Sentiment Score vs Toxicity Score  (Pearson r = {r_sent_tox:.4f})")

# ── Avg engagement by topic ──
eng_t2 = df.groupby("topic_category")["engagement_score"].mean().sort_values()
hbar_chart(eng_t2.index, eng_t2.values, fmt="{:.4f}", title="Avg Engagement by Topic")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
section_header("FINAL SUMMARY — KEY EDA FINDINGS")
total = len(df)
for s in ["Positive","Negative","Neutral"]:
    n = (df["sentiment_label"]==s).sum()
    print(f"  {s:<12} : {n:>4}  ({n/total*100:.1f}%)")

print(f"\n  Most active platform    : {df['platform'].value_counts().idxmax()}")
print(f"  Most common emotion     : {df['emotion_label'].value_counts().idxmax()}")
print(f"  Most discussed topic    : {df['topic_category'].value_counts().idxmax()}")
print(f"  Most active country     : {df['user_location'].value_counts().idxmax()}")
print(f"  Peak posting hour       : {df['hour'].value_counts().idxmax():02d}:00")
print(f"  Avg sentiment score     : {df['sentiment_score'].mean():.4f}")
print(f"  Avg engagement score    : {df['engagement_score'].mean():.4f}")
print(f"  Avg toxicity score      : {df['toxicity_score'].mean():.4f}")
print(f"  Sarcasm rate            : {df['sarcasm_detected'].mean()*100:.1f}%")
print(f"  Spam rate               : {df['spam_flag'].mean()*100:.1f}%")
print(f"  Verified user rate      : {df['user_verified'].mean()*100:.1f}%")
print(f"  Trending post rate      : {df['is_trending_topic'].mean()*100:.1f}%")
print(f"  Missing values (total)  : {df.isnull().sum().sum()}")
print(f"  Duplicate rows          : {df.duplicated().sum()}")

print("""
  All 10 EDA sections printed to terminal successfully ✓
""")