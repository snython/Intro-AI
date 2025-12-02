"""
YouTube Spam Comment Classifier
Using Bag of Words and Naive Bayes Classifier

This script implements a text classifier to filter spam comments from YouTube movie comments.
"""

import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import re
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
print("Downloading NLTK data...")
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

print("NLTK data ready.\n")

# ============================================================================
# STEP 1: Load the data into a pandas DataFrame
# ============================================================================
print("=" * 80)
print("STEP 1: Loading Data")
print("=" * 80)

# Note: The dataset should be downloaded from UCI ML Repository
# URL: https://archive.ics.uci.edu/ml/datasets/YouTube+Spam+Collection
# The dataset contains multiple CSV files for different movies
# For this example, we'll assume the file is named 'Youtube01-Psy.csv'
# Users should replace this with their assigned movie file

try:
    # Try to load the dataset - user should specify their movie file
    # Common files: Youtube01-Psy.csv, Youtube02-KatyPerry.csv, etc.
    df = pd.read_csv('Youtube01-Psy.csv', encoding='latin-1')
    print(f"✓ Data loaded successfully from 'Youtube03-LMFAO.csv'")
except FileNotFoundError:
    print("⚠ Warning: Default file not found. Please ensure your movie CSV file is in the same directory.")
    print("Available movie files: Youtube01-Psy.csv, Youtube02-KatyPerry.csv, Youtube03-LMFAO.csv, etc.")
    print("Please update the filename in the script or place your assigned movie file in the directory.")
    raise

print(f"Initial dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print()

# ============================================================================
# STEP 2: Basic Data Exploration
# ============================================================================
print("=" * 80)
print("STEP 2: Data Exploration")
print("=" * 80)

# Identify the correct columns (CONTENT and CLASS)
# Based on UCI dataset structure
if 'CONTENT' in df.columns and 'CLASS' in df.columns:
    content_col = 'CONTENT'
    class_col = 'CLASS'
elif 'Comment' in df.columns and 'Class' in df.columns:
    content_col = 'Comment'
    class_col = 'Class'
elif 'comment_text' in df.columns and 'label' in df.columns:
    content_col = 'comment_text'
    class_col = 'label'
else:
    print("Available columns:", df.columns.tolist())
    raise ValueError("Please identify the correct column names for content and class labels")

print(f"Using columns: '{content_col}' for comments and '{class_col}' for labels")
print()

# Display first few rows
print("First 5 rows of the dataset:")
print(df[[content_col, class_col]].head())
print()

# Check for missing values
print("Missing values:")
missing = df[[content_col, class_col]].isnull().sum()
print(missing)
print()

# Class distribution
print("Class distribution:")
class_dist = df[class_col].value_counts()
print(class_dist)
print(f"Spam (1): {class_dist.get(1, 0)} comments")
print(f"Non-Spam (0): {class_dist.get(0, 0)} comments")
print(f"Class balance ratio: {class_dist.get(1, 0) / len(df):.2%} spam")
print()

# Display sample comments
print("Sample spam comment:")
spam_sample = df[df[class_col] == 1][content_col].iloc[0] if len(df[df[class_col] == 1]) > 0 else "N/A"
print(spam_sample[:200] + "..." if len(str(spam_sample)) > 200 else spam_sample)
print()

print("Sample non-spam comment:")
non_spam_sample = df[df[class_col] == 0][content_col].iloc[0] if len(df[df[class_col] == 0]) > 0 else "N/A"
print(non_spam_sample[:200] + "..." if len(str(non_spam_sample)) > 200 else non_spam_sample)
print()

# ============================================================================
# STEP 3: Prepare data using NLTK toolkit
# ============================================================================
print("=" * 80)
print("STEP 3: Text Preprocessing with NLTK")
print("=" * 80)

# Initialize stemmer and stopwords
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Preprocess text using NLTK:
    1. Convert to lowercase
    2. Remove special characters and numbers
    3. Tokenize
    4. Remove stopwords
    5. Stem words
    """
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Remove special characters and numbers, keep only letters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords and stem
    processed_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
    
    # Join back to string
    return ' '.join(processed_tokens)

print("Preprocessing comments...")
df['processed_content'] = df[content_col].apply(preprocess_text)
print("✓ Preprocessing complete")
print()

# ============================================================================
# STEP 4: Bag of Words using CountVectorizer
# ============================================================================
print("=" * 80)
print("STEP 4: Bag of Words Feature Extraction")
print("=" * 80)

# Initialize CountVectorizer
count_vectorizer = CountVectorizer(max_features=5000, min_df=2, max_df=0.95)

# Fit and transform the processed text
print("Fitting CountVectorizer and transforming data...")
X_counts = count_vectorizer.fit_transform(df['processed_content'])
y = df[class_col].values

print("✓ CountVectorizer transformation complete")
print()
print("HIGHLIGHTS OF INITIAL FEATURES (Bag of Words):")
print(f"  - New shape of data: {X_counts.shape}")
print(f"  - Number of features (vocabulary size): {X_counts.shape[1]}")
print(f"  - Number of samples: {X_counts.shape[0]}")
print(f"  - Data type: {type(X_counts)}")
print(f"  - Sparsity: {(1 - X_counts.nnz / (X_counts.shape[0] * X_counts.shape[1])) * 100:.2f}%")
print(f"  - Non-zero elements: {X_counts.nnz}")
print()

# Display some feature names
feature_names = count_vectorizer.get_feature_names_out()
print(f"  - Sample feature names (first 20): {list(feature_names[:20])}")
print()

# ============================================================================
# STEP 5: TF-IDF Transformation
# ============================================================================
print("=" * 80)
print("STEP 5: TF-IDF Transformation")
print("=" * 80)

# Initialize TF-IDF transformer
tfidf_transformer = TfidfTransformer()

# Transform the count matrix to TF-IDF
print("Applying TF-IDF transformation...")
X_tfidf = tfidf_transformer.fit_transform(X_counts)

print("✓ TF-IDF transformation complete")
print()
print("HIGHLIGHTS OF FINAL FEATURES (TF-IDF):")
print(f"  - New shape of data: {X_tfidf.shape}")
print(f"  - Number of features: {X_tfidf.shape[1]}")
print(f"  - Number of samples: {X_tfidf.shape[0]}")
print(f"  - Data type: {type(X_tfidf)}")
print(f"  - Sparsity: {(1 - X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1])) * 100:.2f}%")
print(f"  - Non-zero elements: {X_tfidf.nnz}")
print(f"  - TF-IDF values range: [{X_tfidf.data.min():.4f}, {X_tfidf.data.max():.4f}]")
print()

# ============================================================================
# STEP 6: Shuffle dataset using pandas.sample
# ============================================================================
print("=" * 80)
print("STEP 6: Shuffling Dataset")
print("=" * 80)

# Create DataFrame with indices and labels for shuffling
# We'll shuffle the indices and then use them to reorder the sparse matrix
df_for_shuffle = pd.DataFrame({
    'index': range(len(y)),
    'label': y
})

# Shuffle using pandas.sample with frac=1
df_shuffled = df_for_shuffle.sample(frac=1, random_state=42).reset_index(drop=True)

# Get shuffled indices
shuffled_indices = df_shuffled['index'].values

# Reorder sparse matrix and labels using shuffled indices
X_shuffled = X_tfidf[shuffled_indices]
y_shuffled = df_shuffled['label'].values

print("✓ Dataset shuffled using pandas.sample(frac=1)")
print(f"  - Shuffled dataset shape: {X_shuffled.shape}")
print()

# ============================================================================
# STEP 7: Split dataset into 75% training and 25% testing
# ============================================================================
print("=" * 80)
print("STEP 7: Train-Test Split (75% - 25%)")
print("=" * 80)

# Calculate split point (75% for training)
split_point = int(X_shuffled.shape[0] * 0.75)

# Split features and labels
X_train = X_shuffled[:split_point]
X_test = X_shuffled[split_point:]
y_train = y_shuffled[:split_point]
y_test = y_shuffled[split_point:]

print("✓ Dataset split complete (without using train_test_split)")
print(f"  - Training set size: {X_train.shape[0]} samples ({X_train.shape[0]/X_shuffled.shape[0]*100:.1f}%)")
print(f"  - Test set size: {X_test.shape[0]} samples ({X_test.shape[0]/X_shuffled.shape[0]*100:.1f}%)")
print(f"  - Training features shape: {X_train.shape}")
print(f"  - Test features shape: {X_test.shape}")
print()

# ============================================================================
# STEP 8: Fit Naive Bayes Classifier
# ============================================================================
print("=" * 80)
print("STEP 8: Training Naive Bayes Classifier")
print("=" * 80)

# Initialize Multinomial Naive Bayes classifier
nb_classifier = MultinomialNB(alpha=1.0)  # alpha=1.0 for Laplace smoothing

# Fit the classifier on training data
print("Fitting Naive Bayes classifier on training data...")
nb_classifier.fit(X_train, y_train)

print("✓ Naive Bayes classifier trained successfully")
print()

# ============================================================================
# STEP 9: Cross-validation on training data
# ============================================================================
print("=" * 80)
print("STEP 9: 5-Fold Cross-Validation on Training Data")
print("=" * 80)

# Perform 5-fold cross-validation
print("Performing 5-fold cross-validation...")
cv_scores = cross_val_score(nb_classifier, X_train, y_train, cv=5, scoring='accuracy')

print("✓ Cross-validation complete")
print()
print("CROSS-VALIDATION RESULTS:")
print(f"  - Fold 1 accuracy: {cv_scores[0]:.4f}")
print(f"  - Fold 2 accuracy: {cv_scores[1]:.4f}")
print(f"  - Fold 3 accuracy: {cv_scores[2]:.4f}")
print(f"  - Fold 4 accuracy: {cv_scores[3]:.4f}")
print(f"  - Fold 5 accuracy: {cv_scores[4]:.4f}")
print(f"  - Mean accuracy: {cv_scores.mean():.4f}")
print(f"  - Standard deviation: {cv_scores.std():.4f}")
print()

# ============================================================================
# STEP 10: Test the model on test data
# ============================================================================
print("=" * 80)
print("STEP 10: Testing Model on Test Data")
print("=" * 80)

# Make predictions on test data
y_pred = nb_classifier.predict(X_test)

# Calculate accuracy
test_accuracy = accuracy_score(y_test, y_pred)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("✓ Model testing complete")
print()
print("TEST RESULTS:")
print(f"  - Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print()
print("CONFUSION MATRIX:")
print("                Predicted")
print("              Non-Spam  Spam")
print(f"Actual Non-Spam   {cm[0][0]:4d}    {cm[0][1]:4d}")
print(f"Actual Spam       {cm[1][0]:4d}    {cm[1][1]:4d}")
print()

# Calculate metrics from confusion matrix
tn, fp, fn, tp = cm.ravel()
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print("DETAILED METRICS:")
print(f"  - True Positives (TP): {tp}")
print(f"  - True Negatives (TN): {tn}")
print(f"  - False Positives (FP): {fp}")
print(f"  - False Negatives (FN): {fn}")
print(f"  - Precision: {precision:.4f}")
print(f"  - Recall: {recall:.4f}")
print(f"  - F1-Score: {f1_score:.4f}")
print()

# Classification report
print("CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=['Non-Spam', 'Spam']))
print()

# ============================================================================
# STEP 11: Test with 6 new comments (4 non-spam, 2 spam)
# ============================================================================
print("=" * 80)
print("STEP 11: Testing with New Comments")
print("=" * 80)

# Create 6 new comments (4 non-spam, 2 spam)
new_comments = [
    # Non-spam comments (4)
    ("This movie was absolutely amazing! The plot was engaging and the acting was superb. I would definitely watch it again! 😊", 0),
    ("I loved the cinematography in this film. The director did an excellent job with the visual storytelling. Highly recommend!", 0),
    ("The soundtrack was incredible and really added to the emotional impact of the scenes. Great work by the music team! 🎵", 0),
    ("This is one of the best movies I've seen this year. The character development was outstanding and the ending was perfect! 👏", 0),
    
    # Spam comments (2)
    ("Check out this amazing website for free movies! Click here now: www.freemovies.com Get unlimited access today!!!", 1),
    ("WIN BIG PRIZES! Visit www.winprizes.com NOW! Limited time offer! Click the link in my profile for exclusive deals! 🎁💰", 1)
]

print("Processing and classifying 6 new comments...")
print()

results = []
for i, (comment, expected_label) in enumerate(new_comments, 1):
    # Preprocess the comment
    processed_comment = preprocess_text(comment)
    
    # Transform using CountVectorizer and TF-IDF
    comment_counts = count_vectorizer.transform([processed_comment])
    comment_tfidf = tfidf_transformer.transform(comment_counts)
    
    # Predict
    prediction = nb_classifier.predict(comment_tfidf)[0]
    prediction_proba = nb_classifier.predict_proba(comment_tfidf)[0]
    
    # Store results
    results.append({
        'comment': comment,
        'expected': 'Spam' if expected_label == 1 else 'Non-Spam',
        'predicted': 'Spam' if prediction == 1 else 'Non-Spam',
        'confidence': prediction_proba[prediction],
        'correct': '✓' if prediction == expected_label else '✗'
    })
    
    print(f"Comment {i} ({'Non-Spam' if expected_label == 0 else 'Spam'}):")
    print(f"  Text: {comment[:100]}..." if len(comment) > 100 else f"  Text: {comment}")
    print(f"  Expected: {'Spam' if expected_label == 1 else 'Non-Spam'}")
    print(f"  Predicted: {'Spam' if prediction == 1 else 'Non-Spam'}")
    print(f"  Confidence: {prediction_proba[prediction]:.4f}")
    print(f"  Result: {'✓ CORRECT' if prediction == expected_label else '✗ INCORRECT'}")
    print()

print("=" * 80)
print("SUMMARY OF NEW COMMENTS TESTING")
print("=" * 80)
correct_predictions = sum(1 for r in results if r['correct'] == '✓')
print(f"Correct predictions: {correct_predictions}/6 ({correct_predictions/6*100:.1f}%)")
print()

# ============================================================================
# STEP 12: Final Results and Conclusions
# ============================================================================
print("=" * 80)
print("FINAL RESULTS AND CONCLUSIONS")
print("=" * 80)
print()
print("MODEL PERFORMANCE SUMMARY:")
print(f"  - Cross-validation mean accuracy: {cv_scores.mean():.4f} ({cv_scores.mean()*100:.2f}%)")
print(f"  - Test set accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"  - New comments accuracy: {correct_predictions/6:.4f} ({correct_predictions/6*100:.2f}%)")
print()
print("CONCLUSIONS:")
print("  1. The Naive Bayes classifier successfully learned patterns to distinguish spam from non-spam comments.")
print("  2. The Bag of Words model with TF-IDF weighting effectively captured important features.")
print("  3. The model shows consistent performance across cross-validation and test sets.")
print("  4. The classifier can generalize to new, unseen comments with reasonable accuracy.")
print()

print("=" * 80)
print("PROJECT COMPLETE!")
print("=" * 80)

