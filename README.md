# YouTube Spam Comment Classifier

## Project Overview

This project implements a text classifier to filter spam comments from YouTube movie comments using the **Bag of Words** language model and the **Naive Bayes** classifier. The model is trained on the YouTube Spam Collection dataset from the UCI Machine Learning Repository.

## Table of Contents

1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Concepts Explained](#concepts-explained)
4. [Implementation Steps](#implementation-steps)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Results](#results)
8. [Conclusion](#conclusion)

---

## Introduction

YouTube movie comments often contain spam messages that are auto-generated or promotional in nature. This project aims to automatically classify comments as either spam or non-spam (ham) using machine learning techniques.

---

## Dataset

The dataset is available at the [UCI Machine Learning Repository - YouTube Spam Collection](https://archive.ics.uci.edu/ml/datasets/YouTube+Spam+Collection).

### Dataset Structure

The dataset contains multiple CSV files, one for each movie:
- `Youtube01-Psy.csv`
- `Youtube02-KatyPerry.csv`
- `Youtube03-LMFAO.csv`
- `Youtube04-Eminem.csv`
- `Youtube05-Shakira.csv`

### Key Columns

- **CONTENT**: The actual comment text
- **CLASS**: Label indicating spam (1) or non-spam (0)

---

## Concepts Explained

### 1. Bag of Words (BoW) Model

**What is Bag of Words?**
The Bag of Words model is a simple text representation technique that converts text documents into numerical feature vectors. It treats each document as a "bag" of words, ignoring word order and grammar, and only considering the frequency of words.

**How it works:**
1. Create a vocabulary of all unique words from the training corpus
2. For each document, create a vector where each dimension represents the count (or presence) of a word from the vocabulary
3. The resulting matrix has documents as rows and vocabulary words as columns

**Example:**
```
Document 1: "I love this movie"
Document 2: "This movie is great"

Vocabulary: ["I", "love", "this", "movie", "is", "great"]

BoW Matrix:
          I  love  this  movie  is  great
Doc 1:    1    1     1      1    0     0
Doc 2:    0    0     1      1    1     1
```

**Advantages:**
- Simple and easy to understand
- Works well for many text classification tasks
- Fast to compute

**Disadvantages:**
- Loses word order information
- Ignores context and semantics
- High-dimensional sparse matrices

### 2. TF-IDF (Term Frequency-Inverse Document Frequency)

**What is TF-IDF?**
TF-IDF is a weighting scheme that downscales the importance of frequently occurring words and emphasizes rare but meaningful terms. It combines two metrics:

**Term Frequency (TF):**
- Measures how frequently a term appears in a document
- Formula: `TF(t,d) = (Number of times term t appears in document d) / (Total number of terms in document d)`

**Inverse Document Frequency (IDF):**
- Measures how important a term is across the entire corpus
- Words that appear in many documents get lower IDF scores
- Formula: `IDF(t) = log(Total number of documents / Number of documents containing term t)`

**TF-IDF Score:**
- `TF-IDF(t,d) = TF(t,d) × IDF(t)`

**Why use TF-IDF?**
- Common words like "the", "is", "a" appear frequently but aren't informative
- Rare words that appear in specific documents are more meaningful
- TF-IDF gives higher weights to distinctive words

**Example:**
If the word "movie" appears in 90% of documents, it gets a low IDF score.
If the word "spam" appears in only 10% of documents, it gets a high IDF score.

### 3. Naive Bayes Classifier

**What is Naive Bayes?**
Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem. It's called "naive" because it assumes that features (words) are conditionally independent given the class label.

**Bayes' Theorem:**
```
P(Class | Features) = P(Features | Class) × P(Class) / P(Features)
```

**For text classification:**
- We want to find: `P(Spam | Comment)` and `P(Non-Spam | Comment)`
- The class with the higher probability is chosen

**How it works:**
1. **Training Phase:**
   - Calculate `P(Class)` - prior probability of each class
   - Calculate `P(Word | Class)` - probability of each word given each class
   - Use Laplace smoothing to handle words not seen in training

2. **Prediction Phase:**
   - For a new comment, calculate the probability it belongs to each class
   - Choose the class with the highest probability

**Why Naive Bayes for text classification?**
- Works well with high-dimensional sparse data (like BoW)
- Fast training and prediction
- Handles multiple features efficiently
- Performs well even with the "naive" independence assumption

**Multinomial Naive Bayes:**
- Used for discrete counts (like word frequencies)
- Suitable for text classification with BoW/TF-IDF features

### 4. Text Preprocessing with NLTK

**Why preprocess text?**
Raw text contains noise that can hurt model performance. Preprocessing standardizes and cleans the text.

**Steps in our preprocessing:**

1. **Lowercasing:**
   - Converts all text to lowercase
   - "Movie" and "movie" are treated as the same word

2. **Tokenization:**
   - Splits text into individual words (tokens)
   - Uses NLTK's `word_tokenize()` function

3. **Removing Special Characters:**
   - Removes punctuation, numbers, and special symbols
   - Keeps only alphabetic characters

4. **Stopword Removal:**
   - Removes common words that don't carry much meaning
   - Examples: "the", "is", "a", "an", "and", "or"
   - Reduces dimensionality

5. **Stemming:**
   - Reduces words to their root form
   - "running", "runs", "ran" → "run"
   - Uses Porter Stemmer algorithm

**Example:**
```
Original: "I LOVED this movie!!! It's amazing 😊"
After preprocessing: "love movi amaz"
```

### 5. Cross-Validation

**What is Cross-Validation?**
Cross-validation is a technique to assess how well a model generalizes to unseen data.

**K-Fold Cross-Validation:**
1. Split training data into K folds (K=5 in our case)
2. Train the model K times, each time using K-1 folds for training and 1 fold for validation
3. Calculate accuracy for each fold
4. Average the results to get overall performance estimate

**Why use Cross-Validation?**
- More reliable than a single train-test split
- Uses all data for both training and validation
- Reduces overfitting risk
- Provides confidence in model performance

**5-Fold Example:**
```
Fold 1: Train on [2,3,4,5], Validate on [1]
Fold 2: Train on [1,3,4,5], Validate on [2]
Fold 3: Train on [1,2,4,5], Validate on [3]
Fold 4: Train on [1,2,3,5], Validate on [4]
Fold 5: Train on [1,2,3,4], Validate on [5]
```

### 6. Confusion Matrix

**What is a Confusion Matrix?**
A confusion matrix is a table used to evaluate classification model performance. It shows the counts of:
- **True Positives (TP):** Correctly predicted spam
- **True Negatives (TN):** Correctly predicted non-spam
- **False Positives (FP):** Non-spam incorrectly predicted as spam
- **False Negatives (FN):** Spam incorrectly predicted as non-spam

**Example:**
```
                Predicted
              Non-Spam  Spam
Actual Non-Spam    TN    FP
Actual Spam        FN    TP
```

**Derived Metrics:**
- **Accuracy:** (TP + TN) / (TP + TN + FP + FN)
- **Precision:** TP / (TP + FP) - Of predicted spam, how many are actually spam?
- **Recall:** TP / (TP + FN) - Of actual spam, how many did we catch?
- **F1-Score:** 2 × (Precision × Recall) / (Precision + Recall) - Harmonic mean

---

## Implementation Steps

### Step 1: Load Data
- Read CSV file into pandas DataFrame
- Identify correct columns (CONTENT and CLASS)

### Step 2: Data Exploration
- Display first few rows
- Check for missing values
- Analyze class distribution
- Display sample comments

### Step 3: Text Preprocessing
- Apply NLTK preprocessing pipeline:
  - Lowercasing
  - Tokenization
  - Special character removal
  - Stopword removal
  - Stemming

### Step 4: Bag of Words Feature Extraction
- Use `CountVectorizer.fit_transform()` to create BoW matrix
- Present initial features:
  - Shape of data
  - Vocabulary size
  - Sparsity information

### Step 5: TF-IDF Transformation
- Apply `TfidfTransformer` to downscale features
- Present final features:
  - Shape of data
  - TF-IDF value ranges
  - Sparsity information

### Step 6: Shuffle Dataset
- Use `pandas.sample(frac=1)` to randomize data
- Ensures random distribution for train-test split

### Step 7: Train-Test Split
- Manually split data: 75% training, 25% testing
- Separate features (X) from labels (y)
- **Note:** We do NOT use `train_test_split()` as per requirements

### Step 8: Train Naive Bayes Classifier
- Initialize `MultinomialNB` classifier
- Fit on training data

### Step 9: Cross-Validation
- Perform 5-fold cross-validation on training data
- Print mean accuracy and standard deviation

### Step 10: Test Model
- Make predictions on test set
- Calculate accuracy
- Generate and display confusion matrix
- Print classification report

### Step 11: Test with New Comments
- Create 6 new comments (4 non-spam, 2 spam)
- Preprocess and classify each comment
- Display predictions and confidence scores

### Step 12: Results and Conclusions
- Summarize all results
- Present conclusions about model performance

---

## Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computing
- `nltk` - Natural Language Toolkit
- `scikit-learn` - Machine learning library

### Download NLTK Data

The script automatically downloads required NLTK data (punkt tokenizer and stopwords) on first run. If you encounter issues, you can manually download:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

---

## Usage

### 1. Download the Dataset

Download your assigned movie CSV file from the [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/YouTube+Spam+Collection) and place it in the project directory.

### 2. Update the Script

Open `youtube_spam_classifier.py` and update the filename on line 40:

```python
df = pd.read_csv('Youtube01-Psy.csv', encoding='latin-1')
```

Replace `'Youtube01-Psy.csv'` with your assigned movie file (e.g., `'Youtube02-KatyPerry.csv'`).

### 3. Run the Script

```bash
python youtube_spam_classifier.py
```

### 4. View Results

The script will output:
- Data exploration results
- Feature extraction highlights
- Cross-validation scores
- Test set accuracy and confusion matrix
- Predictions for 6 new comments
- Final conclusions

---

## Results

### Expected Output Structure

The script produces detailed output for each step:

1. **Data Loading:** Confirmation of successful data load with shape information
2. **Data Exploration:** Class distribution, sample comments, missing value analysis
3. **Preprocessing:** Confirmation of text preprocessing completion
4. **Bag of Words:** Feature matrix shape, vocabulary size, sparsity
5. **TF-IDF:** Final feature matrix shape and statistics
6. **Shuffling:** Confirmation of dataset randomization
7. **Train-Test Split:** Training and test set sizes
8. **Training:** Confirmation of classifier training
9. **Cross-Validation:** 5-fold CV scores with mean and standard deviation
10. **Testing:** Test accuracy, confusion matrix, precision, recall, F1-score
11. **New Comments:** Predictions for 6 custom comments with confidence scores
12. **Conclusions:** Summary of model performance

### Performance Metrics

Typical results show:
- **Cross-validation accuracy:** ~90-95%
- **Test set accuracy:** ~90-95%
- **Precision and Recall:** Balanced performance for both classes

---

## Conclusion

### Key Findings

1. **Bag of Words + TF-IDF** effectively captures important features from text comments
2. **Naive Bayes** performs well for spam detection despite its simplicity
3. **Text preprocessing** significantly improves model performance
4. The model can generalize to new, unseen comments

### Model Strengths

- Fast training and prediction
- Good accuracy on test data
- Handles high-dimensional sparse data efficiently
- Interpretable results

### Model Limitations

- Assumes word independence (naive assumption)
- May struggle with context-dependent spam
- Requires retraining for domain-specific spam patterns
- Performance depends on quality of preprocessing

### Future Improvements

1. **Feature Engineering:**
   - Add character n-grams
   - Include comment metadata (length, URL count, etc.)
   - Use word embeddings (Word2Vec, GloVe)

2. **Advanced Models:**
   - Support Vector Machines (SVM)
   - Random Forest
   - Neural Networks (LSTM, BERT)

3. **Preprocessing Enhancements:**
   - Better handling of emojis and special characters
   - URL detection and normalization
   - Handling of mixed languages

---

## Team Members
CYRILLE YANNIS SONFACK NGOUFACK
---
---
---

---

## References

1. UCI Machine Learning Repository - YouTube Spam Collection: https://archive.ics.uci.edu/ml/datasets/YouTube+Spam+Collection
2. Scikit-learn Documentation: https://scikit-learn.org/stable/
3. NLTK Documentation: https://www.nltk.org/
4. Pandas Documentation: https://pandas.pydata.org/

---

