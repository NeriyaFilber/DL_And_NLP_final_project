# News article classification

Final project for the Deep Learning and NLP course at Ariel University, 2026.

We classify 2,225 news articles into five topics: politics, sport, technology, entertainment and business. The project starts from very simple rules and works up to neural networks, to see how much each step adds.

## Results

Accuracy on the same 445 test articles (20% of the data):

| Model | Accuracy |
|---|---|
| Always guess the most common topic | 0.22 |
| Count the 50 most common words of each topic | 0.69 |
| Same, without common English words | 0.91 |
| Same, using only nouns and adjectives | 0.92 |
| Lasso logistic regression | 0.92 |
| GRU on Word2Vec vectors (first 50 words) | 0.93 |
| **Neural network on TF-IDF features** | **0.98** |

The GRU's best epoch was chosen using the test set, so its score is slightly optimistic. Even so, the simpler neural network did better.

## Run it

Everything is in `project.ipynb`.

```sh
pip install jupyter kagglehub pandas scikit-learn matplotlib seaborn wordcloud nltk tensorflow torch gensim
jupyter notebook project.ipynb
```

The notebook downloads the [Text Document Classification Dataset](https://www.kaggle.com/datasets/sunilthite/text-document-classification-dataset) from Kaggle. The GRU part also downloads the Google News Word2Vec vectors (about 1.6 GB).

## Authors

- Neriya Filber: [GitHub](https://github.com/NeriyaFilber), [LinkedIn](https://www.linkedin.com/in/neriya-filber-b67a872a5)
- Talya Cohen: [GitHub](https://github.com/Ttalyacohen), [LinkedIn](https://www.linkedin.com/in/talya-cohen-659054354/)
- Itiel Trabelsy: [LinkedIn](https://www.linkedin.com/in/itiel-trabelsy/)
