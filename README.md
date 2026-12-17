# Anime Review Sentiment Analysis

This project classifies MyAnimeList (MAL) anime reviews as **Negative**, **Neutral** or **Positive**. It covers the whole pipeline: scraping the reviews, exploring the data, cleaning the text, training classic and transformer models, evaluating on a held-out test set, and analysing the errors.

The main finding is that Positive and Negative reviews are classified well (F1 around 0.72–0.89), but **Neutral reviews are the main source of errors** (test F1 0.31–0.40). Most of this README's results section explains why.

## Project structure

Run the notebooks in this order.

| Notebook | What it does |
|---|---|
| `00_scraping.ipynb` | Scrapes 100 reviews for each of 15 anime from MAL (1,500 reviews) and saves `mal_reviews.csv`. |
| `01_eda.ipynb` | Explores the data: class balance, words typical of each class, review length, explicit scores in the text, BERT token length. |
| `02_preprocessing.ipynb` | Cleans the text, removes written scores, masks anime titles and character names, makes two text versions, and splits the data into train/val/test. |
| `03_modeling.ipynb` | Trains and tunes TF-IDF + Logistic Regression and TF-IDF + Linear SVM. |
| `04_bert.ipynb` | Fine-tunes `bert-base-uncased` and compares two ways of cutting long reviews and three learning rates. |
| `04.1_bert_chosen_model.ipynb` | Retrains only the chosen BERT model (head+tail, lr 3e-5) on a 4 GB GPU and saves it to `bert_head_tail_3e-05`. Run this instead of `04` if you only need the final model. |
| `05_chosen_model.ipynb` | Compares all models, picks BERT, and evaluates it on the test set. |
| `06_error_analysis.ipynb` | Explains the validation-to-test drop and studies which reviews Logistic Regression and BERT misclassify and why. |
| `07_unseen_anime.ipynb` | Tests whether the model works on anime it never saw in training, and whether masking titles/names helps. |

Data files:

| File | Contents |
|---|---|
| `mal_reviews_labeled.csv` | 1,500 reviews with `title`, `genre`, `rating` (1–10), `recommended` (MAL tag), `review`, `url` and `sentiment` (the label). |
| `train.csv`, `val.csv`, `test.csv` | 1,200 / 150 / 150 reviews with `text_bert`, `text_tfidf` and `label` (0 = Negative, 1 = Neutral, 2 = Positive). |

**Requirements:** Python 3, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `requests`, `beautifulsoup4`. `01_eda`, `04_bert`, `04.1_bert_chosen_model`, `05_chosen_model` and `06_error_analysis` also need `torch` (CUDA build) and `transformers`. A GPU is needed for BERT training.

The trained BERT model (about 440 MB) is not stored in the project. Run `04.1_bert_chosen_model` to create `bert_head_tail_3e-05` before running `05` and `06`. Do not re-run `00_scraping`: MAL reviews change over time, and new reviews would not match the labels in `mal_reviews_labeled.csv`.

## 1. Data collection (`00_scraping`)

Reviews were scraped for 15 popular anime: Sousou no Frieren, Sword Art Online, Boku no Hero Academia, Darling in the FranXX, Nanatsu no Taizai, Kimetsu no Yaiba, Horimiya, Kakegurui, Kanojo Okarishimasu, Oshi no Ko, Nisekoi, Yakusoku no Neverland 2nd Season, Masamune-kun no Revenge, One Punch Man 3 and Hyouka. Each title has exactly 100 reviews.

Every MAL review has a 1–10 rating and a tag chosen by the reviewer: *Recommended*, *Mixed Feelings* or *Not Recommended*.

### Labeling

The sentiment labels were made **from the review text, not from the rating or the MAL tag**. Each review was read and labeled by the opinion it expresses, and part of this work was done manually. The rating and tag were not used to decide any label.

The labels still agree closely with the reviewer's own tag, which is expected because the text and the tag describe the same opinion:

| MAL tag | Negative | Neutral | Positive |
|---|---|---|---|
| Not Recommended | 537 | 10 | 0 |
| Mixed Feelings | 10 | 233 | 9 |
| Recommended | 3 | 13 | 685 |

45 reviews have a label that differs from their MAL tag. These are cases where the text was judged to say something different from the tag the reviewer picked. Because the labeling was partly manual, there is no notebook for this step: `mal_reviews.csv` from `00_scraping` was labeled into `mal_reviews_labeled.csv` outside the code.

## 2. Exploratory data analysis (`01_eda`)

- **Class imbalance:** Positive 694 (46.3%), Negative 550 (36.7%), Neutral 256 (17.1%).
- **Title and sentiment are linked:** some titles are mostly negative (One Punch Man 3, Neverland S2), others mostly positive (Hyouka, Kimetsu no Yaiba). Neutral reviews cluster in Horimiya and Masamune-kun no Revenge. A model could learn title names instead of sentiment, so titles and names are masked later.
- **Vocabulary:** Positive reviews use words like "amazing" and "enjoyed". Negative reviews use "worst", "boring" and "terrible". Neutral reviews have almost no words of their own. Their most distinctive terms are general ones such as "going", "main", "unfortunately" and "not bad".
- **Length:** the median review has 389 words, and the longest has 5,775. Neutral reviews are the longest (median 442 words, vs 397 Positive and 342 Negative). 49.7% of reviews exceed BERT's 512-token limit.
- **Score leakage:** 23–28% of reviews contain a score such as "8/10". The labels come from the text, but a written score is a very direct statement of the reviewer's opinion. A model could rely on it instead of learning the wording, so these scores are removed.

## 3. Preprocessing (`02_preprocessing`)

1. **Basic cleaning:** decode HTML entities, standardize apostrophes, remove URLs and emojis.
2. **Score removal:** remove patterns such as "8/10", "7.5 / 10" and "85 out of 100".
3. **Masking:** replace anime titles with `[TITLE]` and character names with `[NAME]`. Names that are also ordinary English words (Ray, Ruby, Stark) are matched only when capitalized.
4. **Two text versions:**
   - `text_bert` keeps case, punctuation and stopwords.
   - `text_tfidf` is lowercased, without punctuation, numbers and stopwords. Negation words (not, no, never…) are kept so phrases like "not bad" survive.
5. **Split:** 80/10/10 into train/val/test, stratified by label (`random_state=42`).

## 4. Models

### Classic models (`03_modeling`)

TF-IDF features with Logistic Regression and Linear SVM. Both use balanced class weights, because Neutral is the smallest class. Settings were chosen by grid search with stratified 5-fold cross-validation on macro F1. TF-IDF sits inside the pipeline so it is fitted only on training folds.

Best settings:
- **Logistic Regression:** C = 0.01, unigrams + bigrams, min_df = 3. CV macro F1 0.658.
- **Linear SVM:** C = 1, unigrams, min_df = 3. CV macro F1 0.628.

### BERT (`04_bert`)

`bert-base-uncased` fine-tuned for 4 epochs, batch size 16, class-weighted loss, `[TITLE]` and `[NAME]` added as special tokens. Two ways of shortening reviews longer than 512 tokens were compared:
- **Head-only:** keep the first 510 tokens.
- **Head+tail:** keep the first 128 and last 382 tokens, because reviewers often give their verdict at the end.

| Truncation | Learning rate | Best epoch | Val macro F1 | Val Neutral F1 |
|---|---|---|---|---|
| Head-only | 2e-5 | 3 | 0.710 | 0.48 |
| Head+tail | 2e-5 | 3 | 0.742 | 0.52 |
| Head+tail | 3e-5 | 2 | 0.746 | 0.53 |
| Head+tail | 5e-5 | 3 | 0.718 | 0.48 |

Head+tail beats head-only, which supports keeping the end of the review.

### Retrained BERT (`04.1_bert_chosen_model`)

The original model files were too large to share (1.5 GB for all four versions), so the chosen version was retrained with the same settings. To fit a 4 GB laptop GPU (RTX 3050), it processes 2 reviews at a time and updates the weights every 8 batches, which keeps the effective batch size at 16, and uses mixed precision (fp16). Each epoch took about 2 minutes. The retrained model reached a validation macro F1 of **0.715** at epoch 3, against 0.746 in the original run. All BERT results in sections 5–6 use this retrained model.

## 5. Results

### Validation set (n = 150)

| Metric | Logistic Regression | Linear SVM | BERT (original run) | BERT (retrained) |
|---|---|---|---|---|
| Accuracy | 0.78 | 0.78 | 0.79 | 0.78 |
| Macro F1 | 0.72 | 0.67 | 0.75 | 0.72 |
| Negative F1 | 0.81 | 0.84 | 0.81 | 0.81 |
| **Neutral F1** | **0.50** | **0.30** | **0.53** | **0.46** |
| Positive F1 | 0.85 | 0.86 | 0.89 | 0.87 |

BERT was chosen as the final model (`05_chosen_model`) because the original run had the highest validation macro F1. The retrained model ties with Logistic Regression on validation.

### Test set (n = 150)

| Metric | Logistic Regression | BERT (original run) | BERT (retrained) |
|---|---|---|---|
| Accuracy | 0.71 | 0.71 | 0.74 |
| Macro F1 | 0.62 | 0.63 | 0.67 |
| Negative F1 | 0.72 | 0.73 | 0.77 |
| **Neutral F1** | **0.31** | **0.30** | **0.40** |
| Positive F1 | 0.83 | 0.85 | 0.85 |

Every model scores lower on test than on validation, and most of the loss is in Neutral. The retrained BERT is the best model on test, 0.05 macro F1 ahead of Logistic Regression, but this gap is not reliable:
- A bootstrap over the 150 test reviews gives a 95% interval of **-0.05 to +0.14** for the difference, which includes zero.
- The two BERT runs, with the same settings, differ by 0.04 on test. Random variation between training runs is about as large as the gap between models.

The 95% interval for the macro F1 itself is 0.55–0.70 for Logistic Regression and 0.60–0.75 for BERT.

## 6. Why the errors concentrate on the Neutral class

In every model and every setting, Neutral is the weakest class. Its F1 is 0.30–0.53, while Negative and Positive stay at 0.72–0.89. BERT handles Neutral somewhat better than Logistic Regression (test F1 0.40 vs 0.31) but it is still far behind the other classes. The error analysis (`06_error_analysis`) and the EDA point to the following causes.

### 6.1 Neutral sits between the other two classes

Neutral is not a separate kind of opinion. It is the middle of a scale, so it borders both other classes. The ratings were not used for labeling, but comparing them with the text-based labels shows this:

| Rating | Negative | Neutral | Positive |
|---|---|---|---|
| 4 | 125 | 9 | 1 |
| 5 | 26 | 100 | 3 |
| 6 | 12 | 108 | 5 |
| 7 | 3 | 24 | 112 |

Neutral is mainly ratings 5–6, while 4 is almost all Negative and 7 almost all Positive. Reviews in this middle range read alike: a mildly negative review and a mixed one differ only in how much weight the reviewer gives to the good parts. On the test set the error rate for ratings 4–7 is **52% for Logistic Regression and 48% for BERT**, against 11–23% for ratings 1–3 and 8–10.

The test-set confusion matrices show errors in both directions:

| True \ Predicted | LR: Neg | LR: Neu | LR: Pos | BERT: Neg | BERT: Neu | BERT: Pos |
|---|---|---|---|---|---|---|
| Negative | 38 | 10 | 7 | 38 | 12 | 5 |
| **Neutral** | **10** | **8** | **7** | **5** | **11** | **9** |
| Positive | 2 | 8 | 60 | 1 | 7 | 62 |

Logistic Regression finds 8 of the 25 Neutral reviews and BERT 11. The rest are split between Negative and Positive. Negative and Positive are rarely confused with each other (9 of 125 for Logistic Regression, 6 for BERT). Most errors cross into or out of Neutral.

The hardest reviews are Neutral. 23 test reviews are wrong for both models, and 10 of them are Neutral, the largest group even though Neutral is the smallest class.

### 6.2 Neutral reviews contain both positive and negative words

A "Mixed Feelings" review praises some parts and criticizes others. A bag-of-words model adds up these signals, and they cancel out or tip one way depending on which part is longer. The EDA shows Neutral has almost no words of its own. "bad" appears in 48.4% of Neutral reviews, even more often than in Negative ones (44.0%). "great" and "love" appear in Neutral reviews nearly as often as in Positive ones. The few distinctive Neutral words ("unfortunately", "not bad", "trying") are weak and also common in other classes.

### 6.3 Neutral reviews are the longest

Neutral reviews have the highest median length (442 words), because reviewers explain both strengths and weaknesses. For Logistic Regression, longer reviews are harder: its error rate rises from 24% for the shortest quarter of test reviews to 37% for the longest. A long mixed review gives a bag-of-words model more praise and more criticism to add up.

BERT does not have this problem. Its error rate is 24–32% across all length groups and lowest on the longest reviews. Cutting reviews to 512 tokens does not hurt it either: 70 of the 150 test reviews were cut, and BERT's error rate is 26% whether or not a review was cut. Neutral reviews are not cut more often than others (44% vs 45% Negative and 49% Positive). So length explains part of Logistic Regression's Neutral errors, but not BERT's.

### 6.4 Neutral is the smallest class

The training set has only 205 Neutral reviews, against 440 Negative and 555 Positive. Balanced class weights make up for this by giving Neutral errors more weight. The side effect is that both models predict Neutral too often. Only 8 of Logistic Regression's 26 Neutral predictions on the test set are correct (the rest are 10 Negative and 8 Positive reviews), and 11 of BERT's 30 (12 Negative and 7 Positive). The model both misses real Neutral reviews and pulls borderline Negative and Positive reviews into Neutral.

### 6.5 Neutral labels are the noisiest

**42 of the 45 reviews whose label differs from the MAL tag involve the Neutral class**: 23 are Neutral without a "Mixed Feelings" tag, and 19 have "Mixed Feelings" but a different label. These are the reviews where the person labeling judged the text differently from the reviewer's tag, and nearly all of those judgments involve Neutral. Deciding whether a text is "mixed" or "mildly negative" is a judgment call, and with partly manual labeling two similar reviews can end up in different classes. The error analysis also finds Neutral-labeled reviews whose text sounds plainly negative in places ("a complete waste of time", "fatal flaws that altogether ruin my enjoyment"). Reviews like these contain strong negative sentences inside an overall mixed opinion, which makes them hard to label and hard to classify. A model cannot be more consistent than the labels it learns from.

### 6.6 Small test sample

The test set has only 25 Neutral reviews, so one or two more mistakes change Neutral F1 by several points. This explains part of the drop from validation (Neutral F1 0.46–0.53) to test (0.30–0.40).

### Other errors

Negative and Positive errors are rarer and have different causes:
- **Sarcasm:** a review rated 1 ending with "truly the BEST MC EVER" is predicted Positive.
- **Reviews of something else:** a review rated 9 ends by calling the manga "a massive disappointment".
- **Possible labeling mistakes:** a Hyouka review rated 10/10 that calls it "one of the best Anime of all time" is labeled Negative. Most of that review complains about other people's opinions, which may explain the label, but it is worth re-checking.

These examples come from Logistic Regression's errors.

The romance/comedy titles have the highest error rates (Masamune-kun no Revenge 54%, Nisekoi 53%, Horimiya 43%). They also have many Neutral reviews (30, 21 and 34 out of 100), which links back to the Neutral problem.

## 7. Generalization to unseen anime (`07_unseen_anime`)

The original split is random, so every test review comes from an anime that also appears in training. `07` compares a random 15-fold split with leaving out one whole anime at a time, using Logistic Regression on all 1,500 reviews, with and without title/name masking. BERT is not used here, because it would need one fine-tuning run per left-out anime (15 runs, or 30 with and without masking).

| Text | Random split macro F1 | Unseen anime macro F1 | Drop |
|---|---|---|---|
| Masked | 0.651 | 0.630 | 0.021 |
| Unmasked | 0.644 | 0.600 | 0.044 |

- The model still works on new anime, losing only about 0.02 macro F1.
- Masking titles and names helps on new anime: +0.030 macro F1, and half the drop. Without masking, the model can learn that a title like "hyouka" means Positive, which fails on a different anime.
- Neutral F1 stays at 0.31–0.37 in every setting. Neutral is hard whether or not the anime is familiar, which supports the explanation above: the difficulty is in the reviews themselves, not in missing knowledge about the title.

## 8. Conclusion

- The project builds a full sentiment pipeline for MAL reviews. Its preprocessing choices are backed by evidence: removing written scores prevents leakage, masking titles and names helps on unseen anime, and head+tail truncation beats head-only for BERT.
- **Positive and Negative reviews are classified well. Neutral is the weak point** (test F1 0.31 for Logistic Regression, 0.40 for BERT). Neutral is the middle of a rating scale, its reviews mix praise and criticism, the class is the smallest, and its labels are the least consistent. Long reviews add to the problem for Logistic Regression but not for BERT. None of the models can fix this alone, because part of the problem is in how the class is defined and labeled.
- The retrained BERT is the best model on the test set (macro F1 0.67 vs 0.62 for Logistic Regression) and handles Neutral and long reviews better. The gap is not reliable, though: its 95% interval includes zero, and two BERT runs with the same settings differ by 0.04. Logistic Regression is much cheaper to train and easier to explain, so it remains a reasonable alternative.
- The model generalizes to anime it has not seen with a small loss (about 0.02 macro F1).

## 9. Limitations and future work

- **Check the labels.** Write down the labeling guidelines (especially where Neutral ends and Negative/Positive begin), have a second person label a sample to measure agreement, and re-check the 45 reviews whose label differs from the MAL tag.
- **Rethink Neutral.** Options include predicting the 1–10 rating and mapping it to three classes, clearer written rules for what counts as Neutral, or tuning the decision threshold for Neutral instead of using balanced class weights.
- **More data.** 256 Neutral reviews is very few. More reviews or more titles, especially outside shounen and romance, would help.
- **More reliable evaluation.** Use cross-validation or a larger test set, report confidence intervals, and run BERT with several random seeds.
- **Long reviews.** Try splitting reviews into chunks and averaging the predictions, or a long-text model such as Longformer.
- **BERT on unseen anime.** `07` uses only Logistic Regression. Testing BERT with leave-one-title-out would show whether it generalizes as well.
