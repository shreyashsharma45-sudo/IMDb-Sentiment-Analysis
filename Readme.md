# IMDB Movie Review Sentiment Classification

Classifies movie reviews as positive or negative using TF-IDF text features and Logistic Regression, and compares it against a Multinomial Naive Bayes baseline. This is my first text (NLP) project.

## Dataset

- **Source:** IMDB Dataset of 50K Movie Reviews (Kaggle):  https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- **Size:** 50,000 reviews, 2 columns: `review` (text) and `sentiment` (positive / negative)
- **Balance:** 25,000 positive and 25,000 negative before cleaning
- **Missing values:** none

The dataset file (66 MB) is not included in this repo. To run the code, download it from the link above and place `IMDB Dataset.csv` in the same folder as the script.

## Data Cleaning

- **418 duplicate reviews removed** (50,000 to 49,582 rows). This was done *before* the train/test split, so the same review can't end up in both sets.
- **HTML line breaks removed.** About 29,000 reviews contained `<br />` tags, which I replaced with spaces.
- After cleaning, the classes are still nearly balanced (24,884 positive, 24,698 negative), so accuracy is a fair headline metric.

## Method

1. Stratified 80/20 train/test split (39,665 training reviews, 9,917 test reviews, `random_state=42`)
2. **TF-IDF** turns each review into numbers: a word scores high when it appears often in one review but is rare across all reviews, so common filler words count for little. Default `TfidfVectorizer` settings.
3. TF-IDF and the classifier are chained in a scikit-learn **pipeline**, so the vocabulary is learned from training data only (in each CV fold and in the final fit), which avoids data leakage.
4. 5-fold cross-validation on the training set to compare models
5. The test set was used once, at the end, for the final score

## Results

Cross-validation (training data only):

| Model | CV Accuracy |
|---|---|
| Logistic Regression | 89.29% ± 0.21% |
| Multinomial Naive Bayes | 86.26% ± 0.20% |

Final test-set results (Logistic Regression):

| Metric | Value |
|---|---|
| Test accuracy | 89.72% |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.91 | 0.88 | 0.90 |
| Positive | 0.89 | 0.91 | 0.90 |

![Confusion matrix](Confusion_Matrix_Logistic_Regression.png)

Test accuracy (89.72%) is close to the CV score (89.29%), so the model generalizes and isn't overfitting.

## What I Learned

- How TF-IDF converts text into numerical features, and why it belongs inside the pipeline.
- A simple linear model on good text features is a strong baseline: logistic regression beat Naive Bayes by about 3 points.
- Removing duplicates before splitting matters, or the test score can be inflated.

## Limitations

- The model makes more mistakes on negative reviews (571 predicted positive) than on positive ones (448 predicted negative)."I read 10 misclassified reviews (5 from each error type). Most were mixed reviews, where negative-sounding words described plot or flaws the reviewer forgave, or praise came before a negative verdict. A bag-of-words model counts words but can't tell which ones carry the reviewer's verdict. A few labels also looked debatable.
- TF-IDF ignores word order, so it can't handle sarcasm or phrases like "not good" properly.
- The data only covers movie reviews, so the model may not work well on other kinds of text.
- I used mostly default settings and did not tune hyperparameters.

## How to Run

1. Clone the repository:
   ```
   git clone https://github.com/shreyashsharma45-sudo/IMDB-Sentiment-Analysis.git
   ```

2. Go into the project folder:
   ```
   cd IMDB-Sentiment-Analysis
   ```

3. Download `IMDB Dataset.csv` from the Kaggle link above and place it in this folder.

4. Install the required libraries:
   ```
   pip install -r requirements.txt
   ```

5. Run the project:
   ```
   python Movie_Review.py
   ```

## Project Structure

```
IMDB-Sentiment-Analysis/
├── Movie_Review.py
├── requirements.txt
├── Confusion_Matrix_Logistic_Regression.png
├── .gitignore
└── README.md
```