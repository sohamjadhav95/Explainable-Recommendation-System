# Explainable movie recommendations

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sohamjadhav95/Explainable-Recommendation-System/blob/main/Explainable_Recommendations.ipynb) · [View the executed notebook](Explainable_Recommendations.ipynb)

**Can we provide accurate personalised recommendations while transparently explaining how each user's previous preferences influence the final prediction?**

I implemented item-based collaborative filtering on MovieLens 100K and compared it with four alternatives. The notebook shows the films behind a rating prediction, their weights and what happens when someone changes a rating.

## Why did The Tango Lesson get five stars?

On the first split, User 1 had 218 training ratings. For this demonstration I required at least five similar movies in the user's history. *The Tango Lesson* ranked first. All ten movies that contributed to its score had five-star ratings, so the weighted average was exactly five.

![Five most influential past ratings for The Tango Lesson](results/recommendation_explanation.png)

*Eat Drink Man Woman* carried 28% of the weight. Its five-star rating contributed 1.40 stars. Changing that rating to one star lowered the prediction to 3.88 with all similarities held fixed. Only five people had rated both films, so this strong link rests on limited evidence.

![Effect of changing one earlier rating](results/what_if_analysis.png)

To explore another case, edit `user_id` in section 10, `rank` in section 11 or `row_number` in section 12 and rerun from that section onwards.

## Reproduce the experiment

1. Open the Colab link above and select **Runtime → Run all**. A CPU is sufficient.
2. The notebook downloads [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) and verifies its SHA-256 checksum. If the download fails, choose the original [ml-100k.zip](https://files.grouplens.org/datasets/movielens/ml-100k.zip) when prompted. Keep it zipped.
3. Sections 8 and 9 run five splits and summarise the metrics. Sections 10–13 explain individual predictions and show a failure case.

For local execution, run these commands from the repository folder in a Python environment with Python 3.11 or later. If the dataset server is unreachable, place the verified ZIP next to the notebook before running it.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab Explainable_Recommendations.ipynb
```

## Method

The dataset contains 100,000 ratings from 943 users for 1,682 movies. I used five user-stratified 80/20 splits with seeds 42 through 46. Each run used only training ratings to compute means and similarities.

- **Global and item means** provide simple baselines.
- **User Pearson** predicts a rating from similar users' deviations from their training averages.
- **Cosine** compares movies using the people who rated both.
- **Adjusted cosine** subtracts each user's training average before the similarity calculation. Each selected movie's weight equals its similarity divided by the sum of the selected similarities.

I required five shared observations and positive similarity. The main comparison uses up to 30 neighbours. With no suitable neighbour, the model falls back to the item's average and then the global average.

## Results

Mean ± sample standard deviation over five splits. Lower MAE and RMSE indicate smaller errors in stars. Higher NDCG@10 indicates better ordering of known likes.

| Method | MAE | RMSE | NDCG@10, all unseen | NDCG@10, 50+ ratings |
|---|---:|---:|---:|---:|
| Global mean | 0.9481 ± 0.0059 | 1.1299 ± 0.0061 | 0.0138 ± 0.0014 | 0.0275 ± 0.0011 |
| Item mean | 0.8179 ± 0.0059 | 1.0263 ± 0.0059 | 0.0004 ± 0.0003 | 0.0672 ± 0.0024 |
| User Pearson | 0.7381 ± 0.0042 | 0.9446 ± 0.0048 | 0.0016 ± 0.0005 | 0.0925 ± 0.0061 |
| Cosine | 0.8109 ± 0.0041 | 1.0351 ± 0.0036 | 0.0004 ± 0.0002 | 0.0716 ± 0.0030 |
| Adjusted cosine | 0.7566 ± 0.0045 | 0.9666 ± 0.0043 | 0.0007 ± 0.0005 | 0.0814 ± 0.0032 |

User Pearson had the lowest prediction errors. Adjusted cosine improved on ordinary cosine at each tested neighbourhood size. Most of the improvement came between 5 and 20 neighbours.

![Rating errors at five neighbourhood sizes](results/neighbourhood_analysis.png)

### Limits of the evaluation

- A held-out rating of four or five counts as relevant. Unrated movies receive no credit. Users with no relevant movie in the candidate pool are excluded from that ranking metric.
- Full-catalogue rankings were weak. The global mean tied every score, so a fixed random tie order determined its ranking. The second test restricts candidates to films with at least 50 training ratings. Compare methods within each pool because the eligible movies and users can change.
- On average, 98.37% of adjusted cosine test predictions used at least one previous rating. That measures evidence availability. It does not measure whether people trust the explanations.
- The splits overlap and evaluate existing users. They do not simulate future viewing or new users.

[Rating distribution](results/rating_distribution.png) · [Model comparison](results/algorithm_comparison.png) · [Ranking comparison](results/ranking_comparison.png)

## Sources

- Sarwar, Karypis, Konstan and Riedl (2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://grouplens.org/site-content/uploads/Item-Based-WWW-2001.pdf), WWW, pp. 285–295. The notebook implements the weighted-sum method and adds an explanation, a rating-change experiment and a coverage check.
- GroupLens Research, University of Minnesota. [MovieLens 100K dataset and usage terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt). The archive is downloaded separately.
- TensorFlow Datasets. [MovieLens checksum](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/movielens.txt).

**Author** — [Soham Jadhav](https://github.com/sohamjadhav95)
