# =====================================================================
# Australian Schools Priority Targeting Model
# Capstone Industry Project - Data Analysis & Machine Learning Pipeline
# Author: Ahmed Al Rafsan
# =====================================================================

# Goal of this file:
# The client is an Australian small business selling a cultural-education
# product to schools. There are nearly 10,000 schools nationally, and the
# client needed a defensible, data-driven way to decide which schools to
# approach FIRST. This script does that end-to-end: clean the raw data,
# explore it, build a custom priority score, run K-Means segmentation,
# and validate the priorities with a Random Forest classifier.

# Note about the data:
# The real dataset used in the project is private to the client and is
# NOT included in this repository. A small synthetic sample is provided
# in /sample_data so the code is fully runnable as a demonstration.


# ---------------------------------------------------------------------
# STEP 1 - Import the libraries I need
# ---------------------------------------------------------------------
# I am importing only the libraries I actually need. Pandas is for data,
# matplotlib and seaborn are for charts, sklearn is for machine learning.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# I want my charts to look nice
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Hide warnings so the output is cleaner
import warnings
warnings.filterwarnings('ignore')

print("Libraries imported successfully")


# ---------------------------------------------------------------------
# STEP 2 - Load the data
# ---------------------------------------------------------------------
# In the original project this loaded the master Excel file combining
# all state/territory school datasets. For this public version we load
# the synthetic sample CSV that lives alongside this script.

schools = pd.read_csv('../sample_data/sample_schools_synthetic.csv')

# Let me check that it loaded properly
print("Number of rows:", len(schools))
print("Number of columns:", len(schools.columns))
print("First 5 rows:")
print(schools.head())


# ---------------------------------------------------------------------
# STEP 3 - Initial data exploration
# ---------------------------------------------------------------------
# Before I clean anything I want to understand what I have.
# I will look at columns, data types, and missing values.

print("Column names:")
print(schools.columns.tolist())

print("Data types:")
print(schools.dtypes)

# How many missing values in each column?
print("Missing values per column:")
print(schools.isnull().sum())

# How many schools per state?
print("Schools per state:")
print(schools['State'].value_counts())


# ---------------------------------------------------------------------
# STEP 4 - Data Cleaning
# ---------------------------------------------------------------------
# A few columns are critical for this analysis:
#   - Indigenous Enrolments (%) - relevance signal for the client's product
#   - ICSEA - school socio-economic score (lower = more disadvantaged)
#   - Total Enrolments - size of school
#   - Email - needed downstream for the CRM outreach pipeline
#
# I will clean these columns one by one.

# Rename some long column names so my code is shorter and readable
schools = schools.rename(columns={
    'Indigenous Enrolments (%)': 'Indigenous_pct',
    'Total Enrolments': 'Enrolments',
    'School Sector': 'Sector',
    'School Type': 'Type',
    'Language Background Other Than English - Yes (%)': 'LBOTE_pct'
})

# Convert numeric columns properly (sometimes they come as text)
schools['Indigenous_pct'] = pd.to_numeric(schools['Indigenous_pct'], errors='coerce')
schools['ICSEA'] = pd.to_numeric(schools['ICSEA'], errors='coerce')
schools['Enrolments'] = pd.to_numeric(schools['Enrolments'], errors='coerce')
schools['LBOTE_pct'] = pd.to_numeric(schools['LBOTE_pct'], errors='coerce')

# Flag schools that have a contact email (essential for the downstream CRM use case)
schools['Has_Email'] = schools['Email'].notna()
print("Schools with email:", schools['Has_Email'].sum())
print("Schools without email:", (~schools['Has_Email']).sum())

# For Indigenous %, missing values usually mean "very small or zero" - fill with 0
schools['Indigenous_pct'] = schools['Indigenous_pct'].fillna(0)

# For ICSEA, fill missing values with the median (a safe choice for averages)
schools['ICSEA'] = schools['ICSEA'].fillna(schools['ICSEA'].median())

# For Enrolments, also use the median
schools['Enrolments'] = schools['Enrolments'].fillna(schools['Enrolments'].median())

# Check that cleaning worked
print("Missing values after cleaning:")
print(schools[['Indigenous_pct', 'ICSEA', 'Enrolments']].isnull().sum())


# ---------------------------------------------------------------------
# STEP 5 - Feature Engineering: the Priority Score
# ---------------------------------------------------------------------
# I want to create a single "Priority Score" that combines the factors
# that matter most for the client's outreach decision.
#
# My logic:
#   - Higher Indigenous % = more relevant audience = higher priority
#   - Lower ICSEA = school has more need = higher priority
#   - Bigger school = more students reached = small bonus
#
# Weight design rationale:
#   - Indigenous % weight (x2) is highest because product relevance is the
#     single most important signal. A small change here should move the
#     score noticeably.
#   - ICSEA gap (1200 - ICSEA) * 0.05 keeps the magnitude in a comparable
#     band. ICSEA ranges roughly 700-1200, so the gap is roughly 0-500
#     and the contribution stays modest.
#   - Enrolments * 0.01 acts as a tie-breaker - bigger schools edge out
#     similar smaller ones, without dominating the score.

schools['Priority_Score'] = (
    (schools['Indigenous_pct'] * 2)              # weight 2 because most important
    + ((1200 - schools['ICSEA']) * 0.05)         # lower ICSEA = higher score
    + (schools['Enrolments'] * 0.01)             # bigger school = small bonus
)

# Also create a simple "high priority" flag - schools with 10% or more
# Indigenous students. This becomes the supervised-learning target later.
schools['High_Priority'] = (schools['Indigenous_pct'] >= 10).astype(int)

print("Number of high priority schools (Indigenous >= 10%):", schools['High_Priority'].sum())


# ---------------------------------------------------------------------
# STEP 6 - Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------
# Now I will make some charts to understand the data better.
# Each chart answers a question the client might ask.


# Chart 1: How many schools per state?
plt.figure()
state_counts = schools['State'].value_counts()
plt.bar(state_counts.index, state_counts.values, color='#2A7C8C')
plt.title('Number of Schools per State')
plt.xlabel('State')
plt.ylabel('Number of Schools')
for i, value in enumerate(state_counts.values):
    plt.text(i, value + 0.3, str(value), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('chart1_schools_per_state.png', dpi=100)
plt.show()


# Chart 2: How is Indigenous enrolment distributed across schools?
plt.figure()
plt.hist(schools['Indigenous_pct'], bins=30, color='#C8622A', edgecolor='white')
plt.axvline(10, color='red', linestyle='--', label='10% threshold')
plt.title('Distribution of Indigenous Enrolments (%)')
plt.xlabel('Indigenous Enrolments (%)')
plt.ylabel('Number of Schools')
plt.legend()
plt.tight_layout()
plt.savefig('chart2_indigenous_distribution.png', dpi=100)
plt.show()


# Chart 3: Average Indigenous % by State - shows where the biggest opportunity is
plt.figure()
avg_indigenous = schools.groupby('State')['Indigenous_pct'].mean().sort_values(ascending=False)
plt.bar(avg_indigenous.index, avg_indigenous.values, color='#7BC8A4')
plt.title('Average Indigenous Enrolments (%) by State')
plt.xlabel('State')
plt.ylabel('Average Indigenous %')
for i, value in enumerate(avg_indigenous.values):
    plt.text(i, value + 0.5, f'{value:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('chart3_avg_indigenous_by_state.png', dpi=100)
plt.show()


# Chart 4: School Sector breakdown (Government / Catholic / Independent)
plt.figure()
sector_counts = schools['Sector'].value_counts()
plt.pie(sector_counts.values, labels=sector_counts.index, autopct='%1.1f%%',
        colors=['#C8622A', '#2A7C8C', '#E8C882'])
plt.title('School Sector Breakdown')
plt.tight_layout()
plt.savefig('chart4_sector_breakdown.png', dpi=100)
plt.show()


# Chart 5: Indigenous % by Geolocation - urban vs remote schools
plt.figure()
geo_avg = schools.groupby('Geolocation')['Indigenous_pct'].mean().sort_values(ascending=True)
plt.barh(geo_avg.index, geo_avg.values, color='#C8622A')
plt.title('Average Indigenous % by Geolocation')
plt.xlabel('Average Indigenous %')
for i, value in enumerate(geo_avg.values):
    plt.text(value + 0.5, i, f'{value:.1f}%', va='center', fontweight='bold')
plt.tight_layout()
plt.savefig('chart5_indigenous_by_geo.png', dpi=100)
plt.show()


# ---------------------------------------------------------------------
# STEP 7 - K-Means Clustering (Market Segmentation)
# ---------------------------------------------------------------------
# K-Means is an unsupervised algorithm that groups similar schools
# together. I use it to find natural market segments so the client can
# decide which segment to approach first, rather than working from one
# flat sorted list.
#
# Why K-Means? It is simple, fast, scales well, and is appropriate for
# this kind of multi-feature numerical segmentation task.

# Step 7.1 - Pick the features I want to use for clustering
features = ['Indigenous_pct', 'ICSEA', 'Enrolments', 'LBOTE_pct']

# Drop any rows that still have missing values for these features
cluster_data = schools[features].dropna()
print("Rows used for clustering:", len(cluster_data))

# Step 7.2 - Standardise the data (very important for K-Means)
# K-Means uses Euclidean distance, so if one column has big numbers
# (like Enrolments) and another has small numbers (like %), the big
# numbers dominate. StandardScaler puts everything on the same scale.

scaler = StandardScaler()
cluster_data_scaled = scaler.fit_transform(cluster_data)

# Step 7.3 - Find the best number of clusters using the Elbow Method
# I will try k from 2 to 8 and plot the "inertia" (within-cluster sum
# of squared distances). The bend in the curve suggests the best k.

inertias = []
k_range = range(2, 9)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(cluster_data_scaled)
    inertias.append(km.inertia_)

# Plot the elbow chart
plt.figure()
plt.plot(list(k_range), inertias, 'o-', color='#C8622A', linewidth=2, markersize=8)
plt.title('Elbow Method - Choosing k for K-Means')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia (lower = tighter clusters)')
plt.axvline(4, color='red', linestyle='--', label='Chosen: k=4')
plt.legend()
plt.tight_layout()
plt.savefig('chart6_elbow_method.png', dpi=100)
plt.show()

# Step 7.4 - Why I chose k=4:
#   1. The elbow chart bends around k=4 (diminishing returns after that)
#   2. Four segments is interpretable and easy for a non-technical
#      client to act on
#   3. More than 4 segments fragments the market too much for a
#      small-business sales pipeline

kmeans_model = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_data = cluster_data.copy()
cluster_data['Cluster'] = kmeans_model.fit_predict(cluster_data_scaled)

# Merge the cluster labels back onto the main schools dataframe
schools = schools.merge(
    cluster_data[['Cluster']],
    left_index=True,
    right_index=True,
    how='left'
)

# Step 7.5 - Understand what each cluster looks like
print("Cluster sizes:")
print(schools['Cluster'].value_counts().sort_index())

print("Cluster characteristics (average values):")
print(schools.groupby('Cluster')[features].mean().round(2))

# Step 7.6 - Give meaningful names to each cluster based on their
# characteristics. I sort clusters by Indigenous % and label them
# from highest to lowest priority for the client's product.
cluster_means = schools.groupby('Cluster')['Indigenous_pct'].mean().sort_values(ascending=False)

segment_labels = {}
label_names = [
    'Segment 1 - High Priority',
    'Segment 2 - Strong Opportunity',
    'Segment 3 - Mainstream Urban',
    'Segment 4 - Lower Priority'
]

for i, (cluster_id, _) in enumerate(cluster_means.items()):
    segment_labels[cluster_id] = label_names[i]

schools['Segment'] = schools['Cluster'].map(segment_labels)
print("Schools per segment:")
print(schools['Segment'].value_counts())

# Step 7.7 - Visualise the clusters
plt.figure()
colors = ['#C8622A', '#2A7C8C', '#E8C882', '#4A4A6A']
for cluster_id in sorted(schools['Cluster'].dropna().unique()):
    cluster_schools = schools[schools['Cluster'] == cluster_id]
    plt.scatter(
        cluster_schools['ICSEA'],
        cluster_schools['Indigenous_pct'],
        c=colors[int(cluster_id)],
        label=segment_labels[cluster_id],
        alpha=0.5,
        s=15
    )
plt.title('School Segments (K-Means Clustering, k=4)')
plt.xlabel('ICSEA Score')
plt.ylabel('Indigenous Enrolments (%)')
plt.legend(fontsize=8, loc='upper right')
plt.tight_layout()
plt.savefig('chart7_clusters.png', dpi=100)
plt.show()


# ---------------------------------------------------------------------
# STEP 8 - Machine Learning Classification (Random Forest)
# ---------------------------------------------------------------------
# I want a model that can predict whether a NEW school is "high priority"
# from its features alone. This both VALIDATES the priority logic (if the
# model can learn the pattern from independent features, the pattern is
# real) and gives a reusable scoring function for future school data.
#
# Target: High_Priority (1 if Indigenous_pct >= 10%, 0 otherwise)
#
# CRITICAL DESIGN CHOICE - Preventing Data Leakage:
# I deliberately EXCLUDE Indigenous_pct from the model inputs. The target
# is derived directly from Indigenous_pct, so including it would let the
# model "look up the answer" instead of learning. That would give a
# misleadingly perfect score and no real predictive value.

# Step 8.1 - Choose features (without the target leaking in)
ml_features = ['ICSEA', 'Enrolments', 'LBOTE_pct', 'Teaching Staff',
               'Full Time Equivalent Teaching Staff', 'Bottom SEA Quarter (%)']

# Convert any text columns to numbers
for col in ml_features:
    schools[col] = pd.to_numeric(schools[col], errors='coerce')

# Drop rows with missing values for ML
ml_data = schools[ml_features + ['High_Priority']].dropna()
print("Rows used for ML:", len(ml_data))

X = ml_data[ml_features]       # input features
y = ml_data['High_Priority']   # what I want to predict

# Step 8.2 - Split into training and testing data
# 80% for training, 20% for testing
# stratify=y keeps the class balance the same in both splits
# random_state=42 so the results are reproducible
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Step 8.3 - Train the Random Forest model
# Random Forest = many decision trees voting together
# class_weight='balanced' handles the imbalance between the two classes
rf_model = RandomForestClassifier(
    n_estimators=200,        # 200 trees
    max_depth=8,             # not too deep, to avoid overfitting
    random_state=42,
    class_weight='balanced'
)

rf_model.fit(X_train, y_train)
print("Model trained")

# Step 8.4 - Test the model on data it has never seen
y_pred = rf_model.predict(X_test)
y_proba = rf_model.predict_proba(X_test)[:, 1]   # probability of being high priority

# Step 8.5 - Check how good the model is
auc_score = roc_auc_score(y_test, y_proba)
print(f"AUC Score: {auc_score:.3f}")
# AUC near 1.0 = excellent, near 0.5 = random guessing

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Low Priority', 'High Priority']))

# Step 8.6 - Confusion matrix - true positives, false positives, etc.
cm = confusion_matrix(y_test, y_pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
            xticklabels=['Low Priority', 'High Priority'],
            yticklabels=['Low Priority', 'High Priority'])
plt.title('Confusion Matrix - Random Forest Model')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('chart8_confusion_matrix.png', dpi=100)
plt.show()

# Step 8.7 - Feature Importance - which features mattered most?
importance = pd.Series(rf_model.feature_importances_, index=ml_features)
importance = importance.sort_values(ascending=True)

plt.figure()
plt.barh(importance.index, importance.values, color='#2A7C8C')
plt.title('Feature Importance - What the Model Learned From')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('chart9_feature_importance.png', dpi=100)
plt.show()

print("Most important features:")
print(importance.sort_values(ascending=False))


# ---------------------------------------------------------------------
# STEP 9 - Create the Top 200 Priority Schools List
# ---------------------------------------------------------------------
# This is the operational deliverable - a CRM-ready list of the highest
# priority schools the client should approach first. Two filters:
#   1. Must have a contact email (so they are reachable)
#   2. Sorted by Priority Score, take the top 200

# Filter to schools with email only
emailable = schools[schools['Has_Email'] == True].copy()

# Sort by Priority Score (highest first) and take top 200
top_200 = emailable.nlargest(200, 'Priority_Score')

# Pick only the columns needed downstream
top_200_export = top_200[[
    'School Name', 'State', 'Suburb', 'Sector', 'Type', 'Geolocation',
    'Email', 'Enrolments', 'Indigenous_pct', 'ICSEA',
    'Priority_Score', 'Segment'
]].copy()

# Rename for clarity in the exported CSV
top_200_export.columns = [
    'School Name', 'State', 'Suburb', 'Sector', 'Type', 'Remoteness',
    'Email', 'Total Enrolments', 'Indigenous %', 'ICSEA',
    'Priority Score', 'Segment'
]

# Save to CSV file
top_200_export.to_csv('Top200_Priority_Schools_DEMO.csv', index=False)
print("Saved Top200_Priority_Schools_DEMO.csv")
print("Top 5 priority schools (synthetic sample):")
print(top_200_export.head())


# ---------------------------------------------------------------------
# Optional - State-level priority list
# ---------------------------------------------------------------------
# In the real engagement the client wanted a state-specific Phase 1
# rollout list. The same pattern works for any state - just filter
# the emailable dataframe by State before taking nlargest.
#
# Example (uncomment to use):
#
# state_target = 'QLD'
# state_schools = emailable[emailable['State'] == state_target].copy()
# top_200_state = state_schools.nlargest(200, 'Priority_Score')
# top_200_state.to_csv(f'Top200_{state_target}_Priority_Schools_DEMO.csv', index=False)


# ---------------------------------------------------------------------
# STEP 10 - Final Summary
# ---------------------------------------------------------------------

print("=" * 60)
print("KEY FINDINGS (demo run on synthetic sample)")
print("=" * 60)
print(f"Total schools analysed: {len(schools)}")
print(f"Schools with email (contactable): {schools['Has_Email'].sum()}")
print(f"Schools with >=10% Indigenous enrolment: {schools['High_Priority'].sum()}")
print(f"Median Indigenous %: {schools['Indigenous_pct'].median():.1f}%")
print(f"ML Model AUC: {auc_score:.3f}")
print(f"Segments created: 4")
print(f"Priority schools exported: {len(top_200_export)}")
print("=" * 60)

# Save the full cleaned dataset for downstream BI / dashboarding
schools.to_csv('Cleaned_Schools_Data_DEMO.csv', index=False)
print("Saved Cleaned_Schools_Data_DEMO.csv")

print("Analysis complete")
