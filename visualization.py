# =============================================================================
#  VISUALIZATION SCRIPT — Social Media Sentiment Analysis & AI Trends 2026
#  Project    : Real-Time Sentiment Analysis on Social Media
#  Team       : Muhammad Ibrahim | Wajhi Ur Rehman | Muhammad Zohaib Malik
#  Course     : CSC487 — Bahria University Islamabad | Spring 2026
#  Supervisor : Ms. Iqra Javed
#  Dataset    : Social_Media_Sentiment_Analysis_AI_Trends_2026.csv
#               2,200 rows × 27 columns
#
#  Figures produced (10 total):
#    viz_fig1_core_distributions.png
#    viz_fig2_sentiment_deepdive.png
#    viz_fig3_engagement.png
#    viz_fig4_toxicity_sarcasm_spam.png
#    viz_fig5_temporal.png
#    viz_fig6_wordclouds.png
#    viz_fig7_geographic_user.png
#    viz_fig8_correlation.png
#    viz_fig9_hashtags.png
#    viz_fig10_master_dashboard.png
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STYLE — dark theme consistent with your EDA
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0f1117",
    "axes.facecolor":    "#1a1d27",
    "axes.edgecolor":    "#2e3250",
    "axes.labelcolor":   "#c8cfe8",
    "xtick.color":       "#8890b5",
    "ytick.color":       "#8890b5",
    "text.color":        "#c8cfe8",
    "grid.color":        "#2e3250",
    "grid.linewidth":    0.6,
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "legend.facecolor":  "#1e2235",
    "legend.edgecolor":  "#2e3250",
    "legend.labelcolor": "#c8cfe8",
})

# ── Colour palettes ──────────────────────────────────────────────────────────
SENT_PAL  = {"Positive": "#4ade80", "Negative": "#f87171", "Neutral": "#60a5fa"}
PLAT_PAL  = {"YouTube": "#ff4e45",  "Twitter": "#1d9bf0",  "Reddit": "#ff6314"}
EMOT_PAL  = {"Happy": "#4ade80",    "Sad": "#60a5fa",      "Angry": "#f87171",
             "Fear": "#c084fc",     "Neutral": "#94a3b8"}
TOPIC_PAL = ["#f59e0b","#34d399","#818cf8","#f472b6",
             "#38bdf8","#fb923c","#a3e635"]
DAY_ORDER = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

STOPWORDS = {
    "the","a","an","is","it","to","and","of","in","my","i","for","that",
    "this","was","are","on","with","so","just","at","be","we","but","me",
    "you","have","had","not","as","do","from","he","she","they","out","all",
    "up","by","if","its","your","our","can","will","has","been","no","or",
    "about","would","what","some","there","their","am","very","get","got",
    "im","dont","cant","wont","rt","via","like","really",
}


def banner(fig, title, subtitle=""):
    """Add a top-left title + subtitle banner to a figure."""
    fig.text(0.01, 0.985, title, fontsize=16, fontweight="bold",
             color="#e2e8f0", va="top", transform=fig.transFigure)
    if subtitle:
        fig.text(0.01, 0.960, subtitle, fontsize=9.5,
                 color="#8890b5", va="top", transform=fig.transFigure)


def save(name):
    """Save and close the current figure, then print a confirmation."""
    plt.savefig(name, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  ✓  {name}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & PREPARE DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("  LOADING & PREPARING DATA")
print("=" * 65)

df = pd.read_csv("Social_Media_Sentiment_Analysis_AI_Trends_2026.csv")
df["posted_datetime"] = pd.to_datetime(df["posted_datetime"], errors="coerce")
df["hour"]            = df["posted_datetime"].dt.hour
df["month"]           = df["posted_datetime"].dt.month
df["day_of_week"]     = pd.Categorical(
    df["day_of_week"], categories=DAY_ORDER, ordered=True
)

# Derived columns
df["total_engagement"] = df["like_count"] + df["comment_count"] + df["share_count"]
df["engagement_tier"]  = pd.cut(
    df["engagement_score"],
    bins=[0, .33, .66, 1.01],
    labels=["Low", "Medium", "High"]
)

# Numeric encodings (used in correlation figure)
df["sent_num"]   = df["sentiment_label"].map({"Positive": 1, "Neutral": 0, "Negative": -1})
df["verified_n"] = df["user_verified"].astype(int)
df["trending_n"] = df["is_trending_topic"].astype(int)
df["sarcasm_n"]  = df["sarcasm_detected"].astype(int)
df["spam_n"]     = df["spam_flag"].astype(int)

# Pre-compute hourly sentiment pivot (reused in figs 5 & 10)
hour_sent = df.groupby(["hour", "sentiment_label"]).size().unstack(fill_value=0)

print(f"  Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Sentiment counts : {df['sentiment_label'].value_counts().to_dict()}")
print(f"  Platforms        : {df['platform'].unique().tolist()}")
print()


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — CORE DISTRIBUTION DASHBOARD  (3 × 3)
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 1 — Core Distribution Dashboard")

fig1 = plt.figure(figsize=(20, 13), facecolor="#0f1117")
banner(fig1,
       "Core Distribution Dashboard",
       "Sentiment, Platform, Emotion, Topic, Language, Day-of-Week, Flags & Location")
gs = gridspec.GridSpec(3, 3, figure=fig1, top=0.87, hspace=0.52, wspace=0.40)

# A — Sentiment donut
ax = fig1.add_subplot(gs[0, 0])
sc = df["sentiment_label"].value_counts()
wedges, _, ats = ax.pie(
    sc.values, labels=sc.index,
    colors=[SENT_PAL[s] for s in sc.index],
    autopct="%1.1f%%", pctdistance=0.72, startangle=130,
    wedgeprops=dict(width=0.55, edgecolor="#0f1117", linewidth=2)
)
for at in ats:
    at.set_fontsize(10); at.set_color("#0f1117")
ax.text(0, 0, f"{len(df)}\nposts", ha="center", va="center",
        fontsize=13, fontweight="bold", color="#e2e8f0")
ax.set_title("Sentiment Distribution")

# B — Platform bar
ax = fig1.add_subplot(gs[0, 1])
pc = df["platform"].value_counts()
bars = ax.bar(pc.index, pc.values,
              color=[PLAT_PAL[p] for p in pc.index],
              edgecolor="#0f1117", width=0.5)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5,
            str(b.get_height()), ha="center", fontsize=11, color="#e2e8f0")
ax.set_title("Posts per Platform"); ax.set_ylabel("Count")
ax.grid(axis="y"); ax.set_axisbelow(True)

# C — Emotion horizontal bar
ax = fig1.add_subplot(gs[0, 2])
ec = df["emotion_label"].value_counts()
bars = ax.barh(ec.index[::-1], ec.values[::-1],
               color=[EMOT_PAL.get(e, "#94a3b8") for e in ec.index[::-1]],
               edgecolor="#0f1117")
for b in bars:
    ax.text(b.get_width() + 3, b.get_y() + b.get_height() / 2,
            str(int(b.get_width())), va="center", fontsize=10, color="#e2e8f0")
ax.set_title("Emotion Label Distribution"); ax.set_xlabel("Count")
ax.grid(axis="x"); ax.set_axisbelow(True)

# D — Topic category bar
ax = fig1.add_subplot(gs[1, 0])
tc = df["topic_category"].value_counts()
ax.bar(tc.index, tc.values, color=TOPIC_PAL[:len(tc)], edgecolor="#0f1117", width=0.6)
ax.set_title("Topic Category Distribution")
ax.set_ylabel("Count")
ax.set_xticklabels(tc.index, rotation=30, ha="right")
ax.grid(axis="y"); ax.set_axisbelow(True)

# E — Language distribution
ax = fig1.add_subplot(gs[1, 1])
lc = df["language"].value_counts()
lang_full = {"en": "English", "es": "Spanish", "fr": "French",
             "de": "German",  "ur": "Urdu"}
labels = [lang_full.get(l, l) for l in lc.index]
ax.bar(labels, lc.values, color="#38bdf8", edgecolor="#0f1117", width=0.5)
ax.set_title("Language Distribution"); ax.set_ylabel("Count")
ax.set_xticklabels(labels, rotation=20, ha="right")
ax.grid(axis="y"); ax.set_axisbelow(True)

# F — Day of Week
ax = fig1.add_subplot(gs[1, 2])
dc = df["day_of_week"].value_counts().reindex(DAY_ORDER)
ax.bar(dc.index, dc.values, color="#f59e0b", edgecolor="#0f1117", width=0.6)
ax.set_title("Post Volume by Day of Week"); ax.set_ylabel("Count")
ax.grid(axis="y"); ax.set_axisbelow(True)

# G — Boolean flags
ax = fig1.add_subplot(gs[2, 0])
flags = {
    "Verified":  df["user_verified"].sum(),
    "Trending":  df["is_trending_topic"].sum(),
    "Sarcasm":   df["sarcasm_detected"].sum(),
    "Spam":      df["spam_flag"].sum(),
}
bars = ax.bar(flags.keys(), flags.values(),
              color=["#34d399", "#f59e0b", "#c084fc", "#f87171"],
              edgecolor="#0f1117", width=0.5)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5,
            str(int(b.get_height())), ha="center", fontsize=10, color="#e2e8f0")
ax.set_title("Boolean Flag Counts"); ax.set_ylabel("Count")
ax.grid(axis="y"); ax.set_axisbelow(True)

# H — Top 6 locations
ax = fig1.add_subplot(gs[2, 1])
loc_c = df["user_location"].value_counts().head(6)
ax.barh(loc_c.index[::-1], loc_c.values[::-1], color="#818cf8", edgecolor="#0f1117")
for i, v in enumerate(loc_c.values[::-1]):
    ax.text(v + 1, i, str(v), va="center", fontsize=10, color="#e2e8f0")
ax.set_title("Top 6 User Locations"); ax.set_xlabel("Count")
ax.grid(axis="x"); ax.set_axisbelow(True)

# I — Engagement tier pie
ax = fig1.add_subplot(gs[2, 2])
et = df["engagement_tier"].value_counts()
ax.pie(et.values, labels=et.index,
       colors=["#f87171", "#f59e0b", "#4ade80"],
       autopct="%1.1f%%", startangle=120,
       wedgeprops=dict(edgecolor="#0f1117", linewidth=1.5))
ax.set_title("Engagement Tier  (Low / Med / High)")

save("viz_fig1_core_distributions.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — SENTIMENT DEEP-DIVE  (2 × 3)
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 2 — Sentiment Deep-Dive")

fig2 = plt.figure(figsize=(20, 12), facecolor="#0f1117")
banner(fig2, "Sentiment Deep-Dive",
       "Sentiment across platforms, topics, days, emotions, score distributions & boxplots")
gs2 = gridspec.GridSpec(2, 3, figure=fig2, top=0.87, hspace=0.48, wspace=0.40)

# A — Sentiment × Platform grouped bar
ax = fig2.add_subplot(gs2[0, 0])
cp = pd.crosstab(df["platform"], df["sentiment_label"])
x = np.arange(len(cp)); w = 0.26
for i, (s, c) in enumerate(SENT_PAL.items()):
    if s in cp.columns:
        ax.bar(x + i * w, cp[s], w, label=s, color=c, edgecolor="#0f1117")
ax.set_xticks(x + w); ax.set_xticklabels(cp.index)
ax.set_title("Sentiment by Platform"); ax.set_ylabel("Count")
ax.legend(fontsize=9); ax.grid(axis="y"); ax.set_axisbelow(True)

# B — Sentiment × Topic heatmap
ax = fig2.add_subplot(gs2[0, 1])
ct = pd.crosstab(df["topic_category"], df["sentiment_label"])
sns.heatmap(ct, ax=ax, cmap="YlOrRd", annot=True, fmt="d",
            linewidths=0.4, linecolor="#0f1117",
            cbar_kws={"shrink": 0.8}, annot_kws={"size": 9})
ax.set_title("Sentiment × Topic Heatmap")
ax.set_xlabel("Sentiment"); ax.set_ylabel("")
ax.tick_params(axis="x", rotation=0)

# C — Sentiment score KDE
ax = fig2.add_subplot(gs2[0, 2])
for s, c in SENT_PAL.items():
    sub = df[df["sentiment_label"] == s]["sentiment_score"]
    sub.plot.kde(ax=ax, color=c, linewidth=2,
                 label=f"{s}  (μ={sub.mean():.2f})")
ax.axvline(0, color="#8890b5", linewidth=1, linestyle="--")
ax.set_title("Sentiment Score Density"); ax.set_xlabel("Score  (−1 → +1)")
ax.legend(fontsize=9); ax.grid(); ax.set_facecolor("#1a1d27")

# D — Sentiment share by day (stacked bar)
ax = fig2.add_subplot(gs2[1, 0])
cd = pd.crosstab(df["day_of_week"], df["sentiment_label"]).reindex(DAY_ORDER)
cd_pct = cd.div(cd.sum(axis=1), axis=0) * 100
bottom = np.zeros(len(cd_pct))
for s, c in SENT_PAL.items():
    if s in cd_pct.columns:
        ax.bar(cd_pct.index, cd_pct[s], bottom=bottom,
               color=c, label=s, edgecolor="#0f1117")
        bottom += cd_pct[s].values
ax.set_title("Sentiment Share by Day of Week")
ax.set_ylabel("%"); ax.legend(fontsize=9, loc="upper right")

# E — Emotion × Sentiment heatmap
ax = fig2.add_subplot(gs2[1, 1])
ce = pd.crosstab(df["emotion_label"], df["sentiment_label"])
sns.heatmap(ce, ax=ax, cmap="Blues", annot=True, fmt="d",
            linewidths=0.4, linecolor="#0f1117",
            cbar_kws={"shrink": 0.8}, annot_kws={"size": 10})
ax.set_title("Emotion × Sentiment Heatmap")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Emotion")
ax.tick_params(axis="x", rotation=0)

# F — Sentiment score boxplot by platform
ax = fig2.add_subplot(gs2[1, 2])
sns.boxplot(data=df, x="platform", y="sentiment_score",
            palette=PLAT_PAL, ax=ax, linewidth=1.0,
            flierprops=dict(markerfacecolor="#94a3b8", markersize=3))
ax.axhline(0, color="#8890b5", linewidth=1, linestyle="--")
ax.set_title("Sentiment Score by Platform")
ax.set_xlabel(""); ax.grid(axis="y"); ax.set_facecolor("#1a1d27")

save("viz_fig2_sentiment_deepdive.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — ENGAGEMENT ANALYSIS  (2 × 3)
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 3 — Engagement Analysis")

fig3 = plt.figure(figsize=(20, 12), facecolor="#0f1117")
banner(fig3, "Engagement Analysis",
       "Likes, comments, shares and engagement score across sentiment, platform, topic & users")
gs3 = gridspec.GridSpec(2, 3, figure=fig3, top=0.87, hspace=0.50, wspace=0.40)

# A — Engagement violin by sentiment
ax = fig3.add_subplot(gs3[0, 0])
sns.violinplot(data=df, x="sentiment_label", y="engagement_score",
               palette=SENT_PAL, ax=ax, inner="box", linewidth=1.0, cut=0)
ax.set_title("Engagement Score by Sentiment")
ax.set_xlabel(""); ax.grid(axis="y"); ax.set_facecolor("#1a1d27")

# B — Avg likes / comments / shares by platform
ax = fig3.add_subplot(gs3[0, 1])
eng_p = df.groupby("platform")[["like_count", "comment_count", "share_count"]].mean()
x = np.arange(len(eng_p)); w = 0.26
for i, (col, color) in enumerate(zip(
        ["like_count", "comment_count", "share_count"],
        ["#f472b6", "#34d399", "#38bdf8"])):
    ax.bar(x + i * w, eng_p[col], w,
           label=col.replace("_count", "").title(),
           color=color, edgecolor="#0f1117")
ax.set_xticks(x + w); ax.set_xticklabels(eng_p.index)
ax.set_title("Avg Likes / Comments / Shares by Platform")
ax.set_ylabel("Average Count"); ax.legend(fontsize=9)
ax.grid(axis="y"); ax.set_axisbelow(True)

# C — Sentiment score vs engagement scatter
ax = fig3.add_subplot(gs3[0, 2])
for s, c in SENT_PAL.items():
    sub = df[df["sentiment_label"] == s]
    ax.scatter(sub["sentiment_score"], sub["engagement_score"],
               c=c, label=s, alpha=0.5, s=20, edgecolors="none")
ax.set_title("Sentiment Score vs Engagement Score")
ax.set_xlabel("Sentiment Score"); ax.set_ylabel("Engagement Score")
ax.legend(fontsize=9); ax.grid(); ax.set_facecolor("#1a1d27")

# D — Avg engagement score by topic
ax = fig3.add_subplot(gs3[1, 0])
eng_t = df.groupby("topic_category")["engagement_score"].mean().sort_values()
bars = ax.barh(eng_t.index, eng_t.values,
               color=TOPIC_PAL[:len(eng_t)], edgecolor="#0f1117")
for b in bars:
    ax.text(b.get_width() + 0.003, b.get_y() + b.get_height() / 2,
            f"{b.get_width():.3f}", va="center", fontsize=9, color="#e2e8f0")
ax.set_title("Avg Engagement Score by Topic")
ax.set_xlabel("Avg Score"); ax.grid(axis="x"); ax.set_axisbelow(True)

# E — Engagement by verified vs non-verified
ax = fig3.add_subplot(gs3[1, 1])
ver_eng = df.groupby("user_verified")[["like_count", "comment_count", "share_count"]].mean()
ver_eng.index = ["Not Verified", "Verified"]
x = np.arange(len(ver_eng)); w = 0.26
for i, (col, color) in enumerate(zip(
        ["like_count", "comment_count", "share_count"],
        ["#f472b6", "#34d399", "#38bdf8"])):
    ax.bar(x + i * w, ver_eng[col], w,
           label=col.replace("_count", "").title(),
           color=color, edgecolor="#0f1117")
ax.set_xticks(x + w); ax.set_xticklabels(ver_eng.index)
ax.set_title("Avg Engagement: Verified vs Non-Verified")
ax.set_ylabel("Average Count"); ax.legend(fontsize=9)
ax.grid(axis="y"); ax.set_axisbelow(True)

# F — Followers vs engagement scatter
ax = fig3.add_subplot(gs3[1, 2])
for s, c in SENT_PAL.items():
    sub = df[df["sentiment_label"] == s]
    ax.scatter(sub["user_followers_count"] / 1000, sub["engagement_score"],
               c=c, label=s, alpha=0.45, s=18, edgecolors="none")
ax.set_title("Followers (K) vs Engagement Score")
ax.set_xlabel("Followers (thousands)"); ax.set_ylabel("Engagement Score")
ax.legend(fontsize=9); ax.grid(); ax.set_facecolor("#1a1d27")

save("viz_fig3_engagement.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 — TOXICITY, SARCASM & SPAM  (2 × 3)
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 4 — Toxicity, Sarcasm & Spam")

fig4 = plt.figure(figsize=(20, 12), facecolor="#0f1117")
banner(fig4, "Toxicity, Sarcasm & Spam Analysis",
       "Toxic content, sarcasm and spam in relation to sentiment, platform and topic")
gs4 = gridspec.GridSpec(2, 3, figure=fig4, top=0.87, hspace=0.50, wspace=0.40)

# A — Toxicity KDE by sentiment
ax = fig4.add_subplot(gs4[0, 0])
for s, c in SENT_PAL.items():
    sub = df[df["sentiment_label"] == s]["toxicity_score"]
    sub.plot.kde(ax=ax, color=c, linewidth=2,
                 label=f"{s}  (μ={sub.mean():.2f})")
ax.set_title("Toxicity Score Density by Sentiment")
ax.set_xlabel("Toxicity Score  (0–1)"); ax.legend(fontsize=9)
ax.grid(); ax.set_facecolor("#1a1d27")

# B — Toxicity violin by platform
ax = fig4.add_subplot(gs4[0, 1])
sns.violinplot(data=df, x="platform", y="toxicity_score",
               palette=PLAT_PAL, ax=ax, inner="box", linewidth=1.0, cut=0)
ax.set_title("Toxicity Score by Platform")
ax.set_xlabel(""); ax.grid(axis="y"); ax.set_facecolor("#1a1d27")

# C — Sarcasm rate by sentiment (stacked %)
ax = fig4.add_subplot(gs4[0, 2])
sarc = pd.crosstab(df["sentiment_label"], df["sarcasm_detected"])
sarc.columns = ["No Sarcasm", "Sarcasm"]
sarc_pct = sarc.div(sarc.sum(axis=1), axis=0) * 100
sarc_pct.plot(kind="bar", ax=ax, stacked=True,
              color=["#60a5fa", "#f59e0b"], edgecolor="#0f1117", width=0.5)
ax.set_title("Sarcasm Rate by Sentiment")
ax.set_ylabel("%"); ax.set_xlabel("")
ax.set_xticklabels(sarc_pct.index, rotation=0)
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y"); ax.set_axisbelow(True)

# D — Spam rate by platform (stacked %)
ax = fig4.add_subplot(gs4[1, 0])
spam = pd.crosstab(df["platform"], df["spam_flag"])
spam.columns = ["Not Spam", "Spam"]
spam_pct = spam.div(spam.sum(axis=1), axis=0) * 100
spam_pct.plot(kind="bar", ax=ax, stacked=True,
              color=["#34d399", "#f87171"], edgecolor="#0f1117", width=0.5)
ax.set_title("Spam Rate by Platform")
ax.set_ylabel("%"); ax.set_xlabel("")
ax.set_xticklabels(spam_pct.index, rotation=0)
ax.legend(fontsize=9)
ax.grid(axis="y"); ax.set_axisbelow(True)

# E — Avg toxicity by topic
ax = fig4.add_subplot(gs4[1, 1])
tox_t = df.groupby("topic_category")["toxicity_score"].mean().sort_values()
ax.barh(tox_t.index, tox_t.values, color="#f87171", edgecolor="#0f1117")
for i, v in enumerate(tox_t.values):
    ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9, color="#e2e8f0")
ax.set_title("Avg Toxicity Score by Topic")
ax.set_xlabel("Avg Toxicity"); ax.grid(axis="x"); ax.set_axisbelow(True)

# F — Toxicity vs Engagement scatter + trendline
ax = fig4.add_subplot(gs4[1, 2])
for s, c in SENT_PAL.items():
    sub = df[df["sentiment_label"] == s]
    ax.scatter(sub["toxicity_score"], sub["engagement_score"],
               c=c, label=s, alpha=0.5, s=20, edgecolors="none")
z  = np.polyfit(df["toxicity_score"], df["engagement_score"], 1)
xr = np.linspace(0, 1, 100)
r  = df["toxicity_score"].corr(df["engagement_score"])
ax.plot(xr, np.poly1d(z)(xr), "--", color="#e2e8f0", linewidth=1.2,
        label=f"Trend  (r={r:.2f})")
ax.set_title("Toxicity vs Engagement Score")
ax.set_xlabel("Toxicity Score"); ax.set_ylabel("Engagement Score")
ax.legend(fontsize=9); ax.grid(); ax.set_facecolor("#1a1d27")

save("viz_fig4_toxicity_sarcasm_spam.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5 — TEMPORAL TRENDS  (hour line + monthly bar + day×platform heatmap)
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 5 — Temporal Trends")

fig5 = plt.figure(figsize=(20, 13), facecolor="#0f1117")
banner(fig5, "Temporal Trends",
       "Post activity and sentiment patterns across hours, months, and days of the week")
gs5 = gridspec.GridSpec(2, 2, figure=fig5, top=0.87, hspace=0.48, wspace=0.38)

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
month_sent = df.groupby(["month", "sentiment_label"]).size().unstack(fill_value=0)

# A — 24-hour sentiment line (full width)
ax = fig5.add_subplot(gs5[0, :])
for s, c in SENT_PAL.items():
    if s in hour_sent.columns:
        ax.plot(hour_sent.index, hour_sent[s],
                color=c, linewidth=2, label=s, marker="o", markersize=3.5)
        ax.fill_between(hour_sent.index, hour_sent[s], alpha=0.08, color=c)
ax.set_title("24-Hour Sentiment Trend")
ax.set_xlabel("Hour of Day"); ax.set_ylabel("Post Count")
ax.set_xticks(range(0, 24))
ax.set_xticklabels([f"{h:02d}:00" for h in range(24)],
                   rotation=45, ha="right", fontsize=8)
ax.legend(); ax.grid(); ax.set_facecolor("#1a1d27")

# B — Monthly sentiment grouped bar
ax = fig5.add_subplot(gs5[1, 0])
x_m = np.arange(len(month_sent)); w_m = 0.26
for i, (s, c) in enumerate(SENT_PAL.items()):
    if s in month_sent.columns:
        ax.bar(x_m + i * w_m, month_sent[s], w_m, label=s, color=c, edgecolor="#0f1117")
ax.set_xticks(x_m + w_m)
ax.set_xticklabels([MONTH_NAMES[m - 1] for m in month_sent.index], rotation=30)
ax.set_title("Monthly Sentiment Distribution")
ax.set_ylabel("Post Count"); ax.legend(fontsize=9)
ax.grid(axis="y"); ax.set_axisbelow(True)

# C — Day × Platform heatmap
ax = fig5.add_subplot(gs5[1, 1])
day_plat = pd.crosstab(df["day_of_week"], df["platform"]).reindex(DAY_ORDER)
sns.heatmap(day_plat, ax=ax, cmap="YlOrRd", annot=True, fmt="d",
            linewidths=0.4, linecolor="#0f1117",
            cbar_kws={"shrink": 0.8}, annot_kws={"size": 10})
ax.set_title("Day of Week × Platform Heatmap")
ax.set_xlabel("Platform"); ax.set_ylabel("Day")
ax.tick_params(axis="x", rotation=0)

save("viz_fig5_temporal.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6 — WORD CLOUDS  (Positive / Negative / Neutral)
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 6 — Word Clouds")

WC_MAPS = {"Positive": "Greens", "Negative": "Reds", "Neutral": "Blues"}
fig6, axes6 = plt.subplots(1, 3, figsize=(21, 8), facecolor="#0f1117")
banner(fig6, "Word Clouds per Sentiment Class",
       "Most frequent words in Positive, Negative and Neutral posts (stopwords removed)")
for ax, s in zip(axes6, ["Positive", "Negative", "Neutral"]):
    text = " ".join(df[df["sentiment_label"] == s]["post_text"].dropna())
    wc = WordCloud(
        width=750, height=500,
        background_color="#1a1d27",
        colormap=WC_MAPS[s],
        stopwords=STOPWORDS,
        max_words=120,
        prefer_horizontal=0.85,
        collocations=False
    ).generate(text)
    ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
    ax.set_title(f"{s} Posts", fontsize=15, color=SENT_PAL[s], pad=14)
plt.tight_layout(rect=[0, 0, 1, 0.91])
save("viz_fig6_wordclouds.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 7 — GEOGRAPHIC & USER ANALYSIS  (2 × 3)
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 7 — Geographic & User Analysis")

fig7 = plt.figure(figsize=(20, 11), facecolor="#0f1117")
banner(fig7, "Geographic & User Analysis",
       "Post distribution, sentiment and engagement across countries and user types")
gs7 = gridspec.GridSpec(2, 3, figure=fig7, top=0.87, hspace=0.50, wspace=0.40)

loc_top = df["user_location"].value_counts().head(6).index
df_loc  = df[df["user_location"].isin(loc_top)]

# A — Country post count
ax = fig7.add_subplot(gs7[0, 0])
lc2 = df_loc["user_location"].value_counts()
ax.barh(lc2.index[::-1], lc2.values[::-1], color="#818cf8", edgecolor="#0f1117")
for i, v in enumerate(lc2.values[::-1]):
    ax.text(v + 1, i, str(v), va="center", fontsize=10, color="#e2e8f0")
ax.set_title("Post Count by Country"); ax.set_xlabel("Count")
ax.grid(axis="x"); ax.set_axisbelow(True)

# B — Country × Sentiment heatmap
ax = fig7.add_subplot(gs7[0, 1])
loc_sent = pd.crosstab(df_loc["user_location"], df_loc["sentiment_label"])
sns.heatmap(loc_sent, ax=ax, cmap="YlOrRd", annot=True, fmt="d",
            linewidths=0.4, linecolor="#0f1117",
            cbar_kws={"shrink": 0.8}, annot_kws={"size": 10})
ax.set_title("Country × Sentiment Heatmap")
ax.set_xlabel("Sentiment"); ax.set_ylabel("")
ax.tick_params(axis="x", rotation=0)

# C — Avg engagement score by country
ax = fig7.add_subplot(gs7[0, 2])
eng_c = df_loc.groupby("user_location")["engagement_score"].mean().sort_values()
ax.barh(eng_c.index, eng_c.values, color="#f59e0b", edgecolor="#0f1117")
for i, v in enumerate(eng_c.values):
    ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9, color="#e2e8f0")
ax.set_title("Avg Engagement Score by Country")
ax.set_xlabel("Avg Score"); ax.grid(axis="x"); ax.set_axisbelow(True)

# D — Followers KDE: verified vs non-verified
ax = fig7.add_subplot(gs7[1, 0])
for v_bool, label, color in [(True, "Verified", "#34d399"),
                              (False, "Not Verified", "#f87171")]:
    (df[df["user_verified"] == v_bool]["user_followers_count"] / 1000).plot.kde(
        ax=ax, color=color, linewidth=2, label=label)
ax.set_title("Followers (K) Density: Verified vs Not")
ax.set_xlabel("Followers (thousands)"); ax.legend(fontsize=9)
ax.grid(); ax.set_facecolor("#1a1d27")

# E — Verified vs Non-Verified by platform
ax = fig7.add_subplot(gs7[1, 1])
ver_plat = pd.crosstab(df["platform"], df["user_verified"])
ver_plat.columns = ["Not Verified", "Verified"]
ver_plat.plot(kind="bar", ax=ax,
              color=["#f87171", "#34d399"], edgecolor="#0f1117", width=0.5)
ax.set_title("Verified vs Non-Verified by Platform")
ax.set_ylabel("Count"); ax.set_xlabel("")
ax.set_xticklabels(ver_plat.index, rotation=0)
ax.legend(fontsize=9); ax.grid(axis="y"); ax.set_axisbelow(True)

# F — Trending vs non-trending engagement
ax = fig7.add_subplot(gs7[1, 2])
trd = df.groupby("is_trending_topic")[["like_count", "comment_count", "share_count"]].mean()
trd.index = ["Not Trending", "Trending"]
x = np.arange(len(trd)); w = 0.26
for i, (col, color) in enumerate(zip(
        ["like_count", "comment_count", "share_count"],
        ["#f472b6", "#34d399", "#38bdf8"])):
    ax.bar(x + i * w, trd[col], w,
           label=col.replace("_count", "").title(),
           color=color, edgecolor="#0f1117")
ax.set_xticks(x + w); ax.set_xticklabels(trd.index)
ax.set_title("Avg Engagement: Trending vs Not Trending")
ax.set_ylabel("Avg Count"); ax.legend(fontsize=9)
ax.grid(axis="y"); ax.set_axisbelow(True)

save("viz_fig7_geographic_user.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 8 — FULL CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 8 — Correlation Heatmap")

num_cols = [
    "user_followers_count", "post_length", "like_count", "comment_count",
    "share_count", "engagement_score", "sentiment_score", "toxicity_score",
    "sent_num", "verified_n", "trending_n", "sarcasm_n", "spam_n"
]
corr = df[num_cols].corr()

fig8, ax8 = plt.subplots(figsize=(14, 10), facecolor="#0f1117")
banner(fig8, "Full Correlation Heatmap",
       "Pearson correlation among all numeric and boolean-encoded features")
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax8, cmap="coolwarm", center=0,
            annot=True, fmt=".2f", linewidths=0.5, linecolor="#0f1117",
            cbar_kws={"shrink": 0.8}, annot_kws={"size": 8})
ax8.set_title("Correlation Heatmap — All Numeric Features",
              fontsize=14, fontweight="bold", pad=14, color="#e2e8f0")
ax8.set_facecolor("#1a1d27")
plt.tight_layout(rect=[0, 0, 1, 0.94])
save("viz_fig8_correlation.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 9 — TOP-20 HASHTAG ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 9 — Hashtag Analysis")

all_tags = []
for row in df["hashtags"].dropna():
    for t in str(row).split(","):
        t = t.strip().lower()
        if t.startswith("#"):
            all_tags.append(t)

tag_freq = Counter(all_tags)
top_tags = tag_freq.most_common(20)
t_names, t_counts = zip(*top_tags)

fig9, ax9 = plt.subplots(figsize=(14, 8), facecolor="#0f1117")
banner(fig9, "Top 20 Hashtags",
       "Most frequently used hashtags across all platforms and sentiments")
colors_h = plt.cm.plasma(np.linspace(0.15, 0.9, len(t_names)))
bars = ax9.barh(t_names[::-1], t_counts[::-1], color=colors_h, edgecolor="#0f1117")
for b in bars:
    ax9.text(b.get_width() + 1, b.get_y() + b.get_height() / 2,
             str(int(b.get_width())), va="center", fontsize=9, color="#e2e8f0")
ax9.set_xlabel("Frequency"); ax9.set_title("Top 20 Hashtags", pad=14)
ax9.grid(axis="x"); ax9.set_axisbelow(True)
plt.tight_layout(rect=[0, 0, 1, 0.92])
save("viz_fig9_hashtags.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 10 — MASTER SUMMARY DASHBOARD  (4 × 4)
# ─────────────────────────────────────────────────────────────────────────────
print("  FIGURE 10 — Master Summary Dashboard")

fig10 = plt.figure(figsize=(24, 16), facecolor="#0f1117")
banner(fig10,
       "Real-Time Sentiment Analysis — Master Dashboard",
       "CSC487  |  Bahria University Islamabad  |  Spring 2026  "
       "|  Ibrahim · Wajhi · Zohaib  |  Supervisor: Ms. Iqra Javed")
gs10 = gridspec.GridSpec(4, 4, figure=fig10, top=0.88, hspace=0.60, wspace=0.42)

# ── Row 0: KPI cards ──────────────────────────────────────────────────────────
kpis = [
    ("Total Posts",    f"{len(df):,}",                                           "#60a5fa"),
    ("Positive Posts", f"{(df['sentiment_label']=='Positive').sum()} "
                       f"({(df['sentiment_label']=='Positive').mean()*100:.1f}%)", "#4ade80"),
    ("Avg Engagement", f"{df['engagement_score'].mean():.3f}",                   "#f59e0b"),
    ("Avg Toxicity",   f"{df['toxicity_score'].mean():.3f}",                     "#f87171"),
]
for col, (label, val, color) in enumerate(kpis):
    ax = fig10.add_subplot(gs10[0, col])
    ax.set_facecolor("#1e2235")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(2.5)
    ax.text(0.5, 0.60, val, ha="center", va="center",
            fontsize=19, fontweight="bold", color=color, transform=ax.transAxes)
    ax.text(0.5, 0.22, label, ha="center", va="center",
            fontsize=11, color="#8890b5", transform=ax.transAxes)

# ── Row 1: Sentiment bar | Platform bar | Emotion bar | Topic bar ─────────────
for col, (title, col_name, palette) in enumerate([
        ("Sentiment", "sentiment_label", SENT_PAL),
        ("Platform",  "platform",        PLAT_PAL),
]):
    ax = fig10.add_subplot(gs10[1, col])
    vc = df[col_name].value_counts()
    ax.bar(vc.index, vc.values,
           color=[palette[k] for k in vc.index if k in palette],
           edgecolor="#0f1117", width=0.5)
    ax.set_title(f"{title} Distribution"); ax.set_ylabel("Count")
    ax.grid(axis="y"); ax.set_axisbelow(True)

ax = fig10.add_subplot(gs10[1, 2])
ec2 = df["emotion_label"].value_counts()
ax.barh(ec2.index[::-1], ec2.values[::-1],
        color=[EMOT_PAL.get(e, "#94a3b8") for e in ec2.index[::-1]],
        edgecolor="#0f1117")
ax.set_title("Emotion Distribution"); ax.set_xlabel("Count")
ax.grid(axis="x"); ax.set_axisbelow(True)

ax = fig10.add_subplot(gs10[1, 3])
tc2 = df["topic_category"].value_counts()
ax.bar(tc2.index, tc2.values, color=TOPIC_PAL[:len(tc2)], edgecolor="#0f1117", width=0.6)
ax.set_title("Topic Distribution"); ax.set_ylabel("Count")
ax.set_xticklabels(tc2.index, rotation=30, ha="right")
ax.grid(axis="y"); ax.set_axisbelow(True)

# ── Row 2: Hourly trend (2 cols) | Day bar | Toxicity KDE ─────────────────────
ax = fig10.add_subplot(gs10[2, :2])
for s, c in SENT_PAL.items():
    if s in hour_sent.columns:
        ax.plot(hour_sent.index, hour_sent[s],
                color=c, linewidth=2, label=s, marker="o", markersize=3)
        ax.fill_between(hour_sent.index, hour_sent[s], alpha=0.08, color=c)
ax.set_title("24-Hour Sentiment Trend")
ax.set_xlabel("Hour"); ax.set_ylabel("Posts")
ax.set_xticks(range(0, 24, 2)); ax.legend(fontsize=9)
ax.grid(); ax.set_facecolor("#1a1d27")

ax = fig10.add_subplot(gs10[2, 2])
dc2 = df["day_of_week"].value_counts().reindex(DAY_ORDER)
ax.bar(dc2.index, dc2.values, color="#f59e0b", edgecolor="#0f1117", width=0.6)
ax.set_title("Posts by Day"); ax.set_ylabel("Count")
ax.grid(axis="y"); ax.set_axisbelow(True)

ax = fig10.add_subplot(gs10[2, 3])
for s, c in SENT_PAL.items():
    df[df["sentiment_label"] == s]["toxicity_score"].plot.kde(
        ax=ax, color=c, linewidth=2, label=s)
ax.set_title("Toxicity Score Density")
ax.set_xlabel("Toxicity"); ax.legend(fontsize=9)
ax.grid(); ax.set_facecolor("#1a1d27")

# ── Row 3: Platform×Sentiment | Engagement violin | Scatter | Topic engagement ─
ax = fig10.add_subplot(gs10[3, 0])
cp2 = pd.crosstab(df["platform"], df["sentiment_label"])
sns.heatmap(cp2, ax=ax, cmap="Blues", annot=True, fmt="d",
            linewidths=0.4, linecolor="#0f1117",
            cbar=False, annot_kws={"size": 10})
ax.set_title("Platform × Sentiment"); ax.set_xlabel(""); ax.set_ylabel("")
ax.tick_params(axis="x", rotation=0)

ax = fig10.add_subplot(gs10[3, 1])
sns.violinplot(data=df, x="sentiment_label", y="engagement_score",
               palette=SENT_PAL, ax=ax, inner="box", linewidth=1.0, cut=0)
ax.set_title("Engagement by Sentiment")
ax.set_xlabel(""); ax.grid(axis="y"); ax.set_facecolor("#1a1d27")

ax = fig10.add_subplot(gs10[3, 2])
for s, c in SENT_PAL.items():
    sub = df[df["sentiment_label"] == s]
    ax.scatter(sub["sentiment_score"], sub["toxicity_score"],
               c=c, label=s, alpha=0.4, s=15, edgecolors="none")
ax.set_title("Sentiment Score vs Toxicity")
ax.set_xlabel("Sentiment Score"); ax.set_ylabel("Toxicity Score")
ax.legend(fontsize=9); ax.grid(); ax.set_facecolor("#1a1d27")

ax = fig10.add_subplot(gs10[3, 3])
eng_t2 = df.groupby("topic_category")["engagement_score"].mean().sort_values()
ax.barh(eng_t2.index, eng_t2.values,
        color=TOPIC_PAL[:len(eng_t2)], edgecolor="#0f1117")
ax.set_title("Avg Engagement by Topic")
ax.set_xlabel("Score"); ax.grid(axis="x"); ax.set_axisbelow(True)

save("viz_fig10_master_dashboard.png")


# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("  KEY FINDINGS SUMMARY")
print("=" * 65)
total = len(df)
for s in ["Positive", "Negative", "Neutral"]:
    n = (df["sentiment_label"] == s).sum()
    print(f"  {s:<12} : {n:>4}  ({n / total * 100:.1f} %)")

print(f"\n  Most active platform   : {df['platform'].value_counts().idxmax()}")
print(f"  Most common emotion    : {df['emotion_label'].value_counts().idxmax()}")
print(f"  Most discussed topic   : {df['topic_category'].value_counts().idxmax()}")
print(f"  Most active country    : {df['user_location'].value_counts().idxmax()}")
print(f"  Peak posting hour      : {df['hour'].value_counts().idxmax():02d}:00")
print(f"  Avg sentiment score    : {df['sentiment_score'].mean():.4f}")
print(f"  Avg engagement score   : {df['engagement_score'].mean():.4f}")
print(f"  Avg toxicity score     : {df['toxicity_score'].mean():.4f}")
print(f"  Sarcasm rate           : {df['sarcasm_detected'].mean() * 100:.1f} %")
print(f"  Spam rate              : {df['spam_flag'].mean() * 100:.1f} %")
print(f"  Verified user rate     : {df['user_verified'].mean() * 100:.1f} %")
print(f"  Trending post rate     : {df['is_trending_topic'].mean() * 100:.1f} %")
print(f"  Missing values total   : {df.isnull().sum().sum()}")
print(f"  Duplicate rows         : {df.duplicated().sum()}")
print("""
  Output files:
    viz_fig1_core_distributions.png
    viz_fig2_sentiment_deepdive.png
    viz_fig3_engagement.png
    viz_fig4_toxicity_sarcasm_spam.png
    viz_fig5_temporal.png
    viz_fig6_wordclouds.png
    viz_fig7_geographic_user.png
    viz_fig8_correlation.png
    viz_fig9_hashtags.png
    viz_fig10_master_dashboard.png

  All 10 visualization figures saved successfully ✓
""")
