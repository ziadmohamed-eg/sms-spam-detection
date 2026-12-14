# SMS Spam Detection

A binary text classifier that labels SMS messages as ham or spam, built end to end by hand: cleaning, tokenising, TF-IDF, a k-nearest-neighbours classifier written from scratch, and then a comparison against Naive Bayes and logistic regression.

Course exercise from the Instant Data Analysis programme. It started as a k-NN exercise and turned into a comparison that showed the original model was the wrong tool for the job.

## Dataset

The [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), downloaded inside the notebook from the UCI archive. 5,572 raw messages, of which 403 were exact duplicates. After removing duplicates the working set is **5,169 messages**:

| Class | Messages | Share |
| --- | --- | --- |
| Ham | 4,516 | 87.4% |
| Spam | 653 | 12.6% |

The classes are imbalanced about 7 to 1, which is why precision and recall matter more here than accuracy.

## Approach

1. **Load.** `urllib` + `zipfile` pull the archive straight from UCI, then `pandas.read_csv` on the tab-separated `SMSSpamCollection` file into two columns: `label`, `message`.
2. **Explore.** Class counts and percentages, message length and word count by class, the most common words in each class, and the correlation between message length and word count (0.97, they carry the same signal).
3. **Clean.** Lowercase, strip everything that is not a letter, digit or space with a regex, collapse repeated whitespace.
4. **Tokenise and remove stopwords.** Split on whitespace, drop English stopwords from NLTK, rejoin into one processed string per message.
5. **Split.** 80/20 stratified split with `random_state=42`: 4,135 training messages and 1,034 test messages, with the spam share preserved on both sides.
6. **Vectorise.** `TfidfVectorizer` fitted on the training text only, then applied to the test text, giving **7,542 features**.
7. **k-NN.** A classifier implemented from scratch (`KNNScratch`): Euclidean distance from each test vector to every training vector, majority vote among the k nearest. No `sklearn.neighbors`. Run for K = 1, 3 and 5.
8. **Naive Bayes and logistic regression.** `MultinomialNB` and `LogisticRegression(max_iter=1000)` on the same TF-IDF matrices, same split.
9. **Word counts.** The same two ideas again, but with `CountVectorizer` (plain frequencies) instead of TF-IDF.
10. **Evaluate.** Accuracy, precision, recall, F1 and the confusion matrix for every model, then a look at the actual messages the best model got wrong.

## Results

All six models, same preprocessing and the same 80/20 split:

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| k-NN (K=1) | 0.9458 | 1.0000 | 0.5725 | 0.7282 |
| k-NN (K=3) | 0.9188 | 1.0000 | 0.3588 | 0.5281 |
| k-NN (K=5) | 0.9033 | 1.0000 | 0.2366 | 0.3827 |
| Multinomial NB (TF-IDF) | 0.9642 | 1.0000 | 0.7176 | 0.8356 |
| Logistic Regression (TF-IDF) | 0.9584 | 0.9583 | 0.7023 | 0.8106 |
| **Multinomial NB (word counts)** | **0.9816** | **0.9516** | **0.9008** | **0.9255** |

![Model comparison](model_comparison.png)

The best model gets **19 messages wrong out of 1,034**: 6 ham flagged as spam, and 13 spam that slipped through.

![Confusion matrix](confusion_matrix.png)

## What the comparison taught

**1. k-NN is the wrong tool for this data.** It compares each message against every training message and copies the nearest label, so it only catches spam that looks almost identical to spam it has already seen. At K = 1 it catches 75 of the 131 spam messages with no false positives at all; as K grows it gets outvoted by the ham majority and recall collapses (0.57, then 0.36, then 0.24). Models that learn a weight per word fit sparse text far better: Multinomial NB on the very same TF-IDF matrix lifts F1 from 0.728 to 0.836 with nothing else changed.

**2. The bigger effect was the features, not the model.** TF-IDF divides every message by its own length, and those word frequencies are exactly what Naive Bayes counts. Switching from TF-IDF to plain word counts, same model and same split, took F1 from 0.836 to 0.9255 and recall from 0.72 to 0.90.

This is not a magic result. It is a case where measuring properly found the right answer, and the honest headline is that a simple Naive Bayes over word counts beats a from-scratch k-NN by 0.20 F1 on this dataset.

## What it still gets wrong

The 13 missed spam messages read like ordinary text with a phone number buried inside them. The 6 false positives are short everyday messages, for example "I am waiting machan. Call me once you free." More data, or a character-level model that can see inside obfuscated words, would be the next step.

## Tools

Python 3, pandas, numpy, scikit-learn (`train_test_split`, `TfidfVectorizer`, `CountVectorizer`, `MultinomialNB`, `LogisticRegression`, metrics), NLTK (English stopwords), matplotlib.

## How to run

```bash
pip install pandas numpy scikit-learn nltk matplotlib
```

Open `Spam_Detection_Project.ipynb` in Jupyter or Colab and run the cells top to bottom. It needs an internet connection: the dataset is downloaded from UCI at the start, and the notebook runs `nltk.download('stopwords')`.

Expect a few minutes of runtime. The k-NN is a plain Python loop: 1,034 test messages are each compared against 4,135 training vectors of 7,542 dimensions, once per value of K.

The notebook's explanatory markdown is in Arabic and its code is in English.
