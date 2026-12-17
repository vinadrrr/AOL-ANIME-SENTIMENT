# Anime Review Sentiment Analysis

This project classifies MyAnimeList (MAL) user reviews as **Negative**, **Neutral** or **Positive**. It compares TF-IDF with linear classifiers against a fine-tuned BERT model. It then checks where the models fail and how well they work on anime they have never seen.

## Dataset

- **Source:** user reviews scraped from MyAnimeList.
- **Size:** 1,500 reviews, 100 each from 15 anime.
- **Titles:** Sousou no Frieren, Sword Art Online, Boku no Hero Academia, Darling in the FranXX, Nanatsu no Taizai, Kimetsu no Yaiba, Horimiya, Kakegurui, Kanojo Okarishimasu, Oshi no Ko, Nisekoi, Yakusoku no Neverland 2nd Season, Masamune-kun no Revenge, One Punch Man 3 and Hyouka.
- **Columns:** title, genre, rating (1-10), MAL tag (Recommended / Mixed Feelings / Not Recommended), review text, URL and sentiment label.
- **Labels:** assigned manually. They follow the MAL tag closely, and 45 of 1,500 labels differ from it:

| MAL tag | Negative | Neutral | Positive |
|---|---|---|---|
| Not Recommended | 537 | 10 | 0 |
| Mixed Feelings | 10 | 233 | 9 |
| Recommended | 3 | 13 | 685 |

- **Class balance:** Positive 694 (46.3%), Negative 550 (36.7%), Neutral 256 (17.1%).

## Project files

| File | Contents |
|---|---|
| `00_scraping.ipynb` | Scrapes the reviews into `mal_reviews.csv` |
| `mal_reviews_labeled.csv` | The scraped reviews with manual sentiment labels |
| `01_eda.ipynb` | Exploratory data analysis |
| `02_preprocessing.ipynb` | Cleaning, masking, and the train/val/test split |
| `train.csv`, `val.csv`, `test.csv` | Preprocessed splits (1,200 / 150 / 150 reviews) |
| `03_modeling.ipynb` | TF-IDF with Logistic Regression and Linear SVM |
| `04_bert.ipynb` | BERT fine-tuning experiments |
| `05_chosen_model.ipynb` | Model comparison and final test-set evaluation |
| `06_error_analysis.ipynb` | Where and why the models make mistakes |
| `07_unseen_anime.ipynb` | Performance on anime left out of training, and the effect of masking |

## Workflow

### 1. Scraping (`00`)

The notebook uses `requests` and `BeautifulSoup` to collect the first 100 reviews of each title. It waits 3 seconds between page requests. Review text is capped at 32,000 characters.

### 2. Labeling

Each review was labeled by hand as Negative, Neutral or Positive. The result is `mal_reviews_labeled.csv`.

### 3. Exploratory data analysis (`01`)

| Finding | Decision it led to |
|---|---|
| Classes are imbalanced, with Neutral at only 17% | Stratified split, balanced class weights, and macro F1 as the main metric |
| Some titles are mostly negative (One Punch Man 3, Neverland S2) and others mostly positive (Hyouka, Kimetsu no Yaiba) | Mask anime titles and character names so models can't use them as shortcuts |
| Words like "worst", "boring" and "terrible" mark Negative reviews; "not bad" and "unfortunately" mark Neutral ones | Keep negation words and use bigrams |
| 23-28% of reviews contain a written score such as "8/10" | Remove written scores, since they give away the label |
| The median review has 389 words, and 49.7% are longer than BERT's 512-token limit | Compare two ways of cutting long reviews for BERT |
| Neutral reviews are the longest (median 442 words, against 397 for Positive and 342 for Negative) | Noted as a sign that Neutral reviews discuss both strengths and weaknesses |

### 4. Preprocessing (`02`)

1. **Basic cleaning:** decode HTML entities, standardize apostrophes, and remove URLs and emojis.
2. **Score removal:** delete patterns such as `8/10`, `7.5 / 10` and `9 out of 10`.
3. **Masking:** replace anime titles and their aliases with `[TITLE]`, and about 100 character names with `[NAME]`. Names that are also ordinary words (Ruby, Ray, Ban and others) are matched only when capitalized.
4. **Two text versions:**
   - `text_bert` keeps case, punctuation and stopwords.
   - `text_tfidf` is lowercased, with punctuation, numbers and stopwords removed. Negation words are kept, and "n't" is expanded to "not".
5. **Split:** stratified 80/10/10 into train (1,200), validation (150) and test (150), with `random_state=42`.

### 5. Classic models (`03`)

- **Models:** TF-IDF (sublinear term frequency) combined with Logistic Regression or Linear SVM, both with balanced class weights.
- **Tuning:** grid search over n-gram range, `min_df` and `C`, using stratified 5-fold cross-validation on the training set and scored on macro F1.
- **Leakage control:** TF-IDF sits inside the pipeline, so it is fitted only on the training folds.
- **Best Logistic Regression settings:** `C=0.01`, `min_df=3`, unigrams and bigrams.

### 6. BERT (`04`)

- **Model:** `bert-base-uncased`, with `[TITLE]` and `[NAME]` added as special tokens.
- **Training:** class-weighted cross-entropy loss, AdamW optimizer, linear warmup schedule, batch size 16, 4 epochs and seed 42. The best epoch is chosen by validation macro F1.
- **Truncation strategies compared:**
  - **Head-only:** keep the first 510 tokens.
  - **Head+tail:** keep the first 128 and the last 382 tokens.
- **Learning rates tried:** 2e-5, 3e-5 and 5e-5.

### 7. Final model (`05`)

BERT with head+tail truncation and learning rate 3e-5 was chosen because it had the highest validation macro F1. It was then evaluated once on the test set.

### 8. Error analysis (`06`)

Logistic Regression is evaluated on both validation and test, and a bootstrap gives a confidence interval for the test score. Errors are then broken down by rating, review length, title and agreement with the MAL tag. Misclassified reviews with clear ratings are read one by one.

### 9. Unseen anime (`07`)

Logistic Regression is evaluated on all 1,500 reviews in two ways:

- **Random split:** stratified 15-fold cross-validation.
- **Unseen anime:** leave-one-title-out, where each fold holds out all 100 reviews of one anime.

Each setup is run with masked and unmasked text.

## Results

### Validation set (150 reviews)

| Model | Accuracy | Macro F1 | Negative F1 | Neutral F1 | Positive F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.78 | 0.72 | 0.81 | 0.50 | 0.85 |
| Linear SVM | 0.78 | 0.67 | 0.84 | 0.30 | 0.86 |
| BERT head+tail, lr 3e-5 | 0.79 | 0.75 | 0.81 | 0.53 | 0.89 |

BERT experiments on the validation set:

| Truncation | Learning rate | Best epoch | Macro F1 | Accuracy | Neutral F1 |
|---|---|---|---|---|---|
| Head-only | 2e-5 | 3 | 0.710 | 0.75 | 0.48 |
| Head+tail | 2e-5 | 3 | 0.742 | 0.79 | 0.52 |
| Head+tail | 3e-5 | 2 | 0.746 | 0.79 | 0.53 |
| Head+tail | 5e-5 | 3 | 0.718 | 0.77 | 0.48 |

Head+tail beat head-only at the same learning rate (0.742 vs 0.710).

### Test set (150 reviews)

| Model | Accuracy | Macro F1 | Negative F1 | Neutral F1 | Positive F1 |
|---|---|---|---|---|---|
| BERT head+tail, lr 3e-5 | 0.71 | 0.63 | 0.73 | 0.30 | 0.85 |
| Logistic Regression | 0.71 | 0.62 | 0.72 | 0.31 | 0.83 |

The 95% bootstrap interval for Logistic Regression's test macro F1 is **0.55-0.70**.

### Error analysis (Logistic Regression, test set)

| Breakdown | Error rate |
|---|---|
| Rating 1-3 | 23% |
| Rating 4-7 | 52% |
| Rating 8-10 | 12% |
| Shortest quarter of reviews | 24% |
| Longest quarter of reviews | 37% |
| Masamune-kun no Revenge / Nisekoi / Horimiya | 54% / 53% / 43% |

Only 8 of the model's 26 Neutral predictions were correct.

### Unseen anime (Logistic Regression, all 1,500 reviews)

| Text | Random split macro F1 | Unseen anime macro F1 | Drop |
|---|---|---|---|
| Masked | 0.651 | 0.630 | 0.021 |
| Unmasked | 0.644 | 0.600 | 0.044 |

## Conclusions

1. **BERT and Logistic Regression perform about the same.** BERT led on validation (0.75 vs 0.72), but on the test set the two are tied (0.63 vs 0.62). Both differences are well inside the 0.55-0.70 confidence interval, so a 150-review split can't tell the models apart. Logistic Regression is much cheaper to train and run, which makes it a reasonable alternative.
2. **The validation-to-test drop comes from the data split, not from BERT.** Both models lose about 0.10 macro F1 on test. The test split is harder, especially for Neutral.
3. **Neutral is the main weakness.** Its F1 stays between 0.30 and 0.53 in every experiment, while Negative and Positive reach 0.72-0.89. Neutral reviews mix praise and criticism, and most errors fall on ratings 4-7, where the class borders are.
4. **Keeping the end of long reviews helps BERT.** Head+tail truncation beat head-only, which fits the observation that reviewers often state their verdict at the end.
5. **The model works on new anime.** Leaving an anime out of training costs only about 0.02 macro F1 with masking.
6. **Masking titles and names was a good decision.** It makes little difference on the random split (+0.007) but adds 0.030 on unseen anime and halves the drop.
7. **Some errors come from the labels or the text, not the model.** Examples include a 10/10 review labeled Negative, reviews rated 5-6 whose text is clearly negative, and sarcasm such as "truly the BEST MC EVER" in a review rated 1.

## Limitations

- The validation and test sets have only 150 reviews each, with 25-26 Neutral reviews, so scores vary a lot between splits.
- BERT was trained with one seed, and its epoch and settings were chosen on the validation set.
- Labels were made by one person, with no agreement check.
- The data covers 15 popular titles, mostly shounen and romance, so results may not hold for other genres.
- The Logistic Regression settings used in `06` and `07` were tuned on the random split.

## Future work

- Review the 45 labels that differ from the MAL tag, and measure agreement on a sample labeled by a second person (Cohen's kappa).
- Train BERT with several seeds and report the mean and standard deviation.
- Use cross-validation or a larger test set instead of a single 150-review split.
- Improve Neutral by tuning the decision threshold, or treat the task as ordered by predicting the rating.
- Try models that handle long text (chunking, Longformer) or stronger pretrained models (RoBERTa, DeBERTa).
- Collect more reviews and more titles across more genres.

## How to run

1. Install the requirements: `pip install pandas numpy scikit-learn matplotlib requests beautifulsoup4 torch transformers`
2. Run the notebooks in order from `00` to `07`.
   - Skip `00` if you want to use the existing `mal_reviews_labeled.csv`. Scraping produces unlabeled data, and the labels must be added by hand.
   - `06` and `07` need only scikit-learn and run in under a minute.
3. The trained BERT model folders (such as `bert_head_tail_3e-05`, about 400 MB each) are not included. `05` needs this folder, so either get it from the original author or retrain it with `04`. Training needs a GPU, and on a 4 GB GPU you will likely need a smaller batch size.
