# SMS Spam Detection

A binary text classifier that labels SMS messages as ham or spam, using TF-IDF features and a k-nearest-neighbours classifier written from scratch.

Course exercise from the Instant Data Analysis programme: build the full text-classification pipeline by hand, from raw text to precision, recall and F1.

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
7. **Model.** A k-NN classifier implemented from scratch (`KNNScratch`): Euclidean distance from each test vector to every training vector, majority vote among the k nearest. No `sklearn.neighbors`.
8. **Evaluate.** Accuracy, precision, recall, F1 and the confusion matrix for K = 1, 3 and 5, plus a bar chart comparing them.

## Results (k-NN)

| K | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| 1 | 0.9458 | 1.0000 | 0.5725 | **0.7282** |
| 3 | 0.9188 | 1.0000 | 0.3588 | 0.5281 |
| 5 | 0.9033 | 1.0000 | 0.2366 | 0.3827 |

The k-NN baseline's best F1 is **0.728 at K = 1**. At that setting the model caught 75 of the 131 spam messages in the test set and flagged no ham as spam: precision is perfect, recall is the weak side. Accuracy looks high (94.6%) mainly because 87% of the data is ham.

## An honest note on the model

k-NN was the model the exercise asked for, and it is a poor fit for this kind of data. TF-IDF vectors are high-dimensional and sparse, so distances concentrate: as dimensions grow, the nearest and farthest neighbours end up almost equally far apart, and "nearest" stops meaning much. The numbers show it plainly: precision stays at 1.0 while recall collapses as K grows, because larger neighbourhoods get outvoted by the ham majority.

For a real spam filter I would use **Naive Bayes or logistic regression**, which handle sparse high-dimensional text much better and would very likely score higher F1 on this dataset. k-NN is kept here because it was the assignment and because writing the distance loop by hand was the point of the exercise.

## Tools

Python 3, pandas, numpy, scikit-learn (`train_test_split`, `TfidfVectorizer`, metrics), NLTK (English stopwords), matplotlib.

## How to run

```bash
pip install pandas numpy scikit-learn nltk matplotlib
```

Open `Spam_Detection_Project.ipynb` in Jupyter or Colab and run the cells top to bottom. It needs an internet connection: the dataset is downloaded from UCI at the start, and the notebook runs `nltk.download('stopwords')`.

Expect a few minutes of runtime. The k-NN is a plain Python loop: 1,034 test messages are each compared against 4,135 training vectors of 7,542 dimensions, once per value of K.
