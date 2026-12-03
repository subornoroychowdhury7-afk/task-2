# Task 2: Content-Based Restaurant Recommendation System

**Cognifyz Technologies — Machine Learning Internship Program**

An end-to-end, production-grade **content-based restaurant recommendation system** that matches diners to restaurants based on cuisine preferences, price tier, within-currency budget, location, dining services (online delivery & table booking), and Bayesian credibility-weighted star ratings.

---

## Key Deliverables

| File | Description |
| :--- | :--- |
| [Task_2_Restaurant_Recommendation.ipynb](Task_2_Restaurant_Recommendation.ipynb) | Fully executed, self-contained **Jupyter Notebook** & **Google Colab** workbook with EDA, visualizations, preprocessing, clustering, Sklearn/PyTorch/Keras models, user testing, and summary. |
| [restaurant_recommender.py](restaurant_recommender.py) | Modular Python implementation featuring `RestaurantRecommenderSystem`, `UserPreferences`, `ContentFeatureSpace`, item-to-item *"More Like This"* similarity, and quantitative evaluation suite. |
| [Task_2_Restaurant_Recommendation_Presentation.pptx](Task_2_Restaurant_Recommendation_Presentation.pptx) | 11-slide executive presentation written in clear, plain English with embedded high-DPI charts for technical and non-technical audiences. |
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | Organized 5-day, 7-phase project schedule and milestone timeline. |
| [tests/test_recommender.py](tests/test_recommender.py) | Automated `pytest` verification suite covering preprocessing invariants, ranking monotonicity, brand diversity, model benchmarks, and edge cases. |
| [requirements.txt](requirements.txt) | Exact pinned Python environment dependencies. |

---

## Dataset & Preprocessing Highlights (`Dataset .csv`)

- **Scale**: `9,551` unique restaurants across `15` countries, `141` cities, `12` currencies, and `146` distinct cuisine tags (`21` raw columns, `0` duplicate IDs).
- **Missing & Hidden Anomaly Handling (Zero Rows Dropped)**:
  - `9` missing `Cuisines` rows preserved with `Cuisines_Missing` flag and `"Unspecified"` imputation.
  - `2,148` unrated rows (`Aggregate rating == 0.0`, all $\le 3$ votes) separated via `Is_Rated` and stabilized via **Bayesian Weighted Rating** ($C = 3.44$, $m = 60$).
  - `18` zero-cost entries imputed using `(Country Code, Price range)` medians; `Average Cost for two` normalized within each of the 12 currencies (`Cost_Percentile`, `Cost_Within_Currency_Z`).
  - `499` `(0, 0)` coordinates imputed with valid city centroids (`Coords_Valid` flag).
  - UTF-8 replacement character artifacts fixed (*Brasília*, *São Paulo*, *İstanbul*, *Döner*, *Börek*, *Pounds(£)*) and zero-variance column `Switch to order menu` excluded.
- **Brand Diversity Protection**: Deduplicates multi-outlet chains (e.g., *Cafe Coffee Day*: 83 outlets, *Domino's Pizza*: 79, *Subway*: 63) so Top-N lists present distinct restaurant choices.

---

## Setup & Execution

### 1. Local Jupyter Notebook / Python (`.venv`)
```powershell
# Activate the pre-configured virtual environment
.\.venv\Scripts\Activate.ps1

# Run automated tests
python -m pytest -v

# Run standalone recommender demo & benchmark
python restaurant_recommender.py

# Launch Jupyter Notebook (select kernel: "Python (Task-2 ML)")
jupyter notebook Task_2_Restaurant_Recommendation.ipynb
```

### 2. Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and upload `Task_2_Restaurant_Recommendation.ipynb`.
2. Upload `Dataset .csv` (or `Dataset.csv`) in the Colab file sidebar (or when prompted by Cell 2).
3. Click **Runtime -> Run all**. The notebook automatically detects Google Colab and uses TensorFlow/Keras natively.

---

## Model Architecture Summary

1. **Popularity Baseline**: Non-personalized quality ranking benchmark.
2. **Scikit-Learn Weighted Multi-Criteria Cosine Engine**: Exact + n-gram TF-IDF cuisine vectors combined with price, service, location, and Bayesian quality weights (`0.40 / 0.18 / 0.12 / 0.12 / 0.18`).
3. **PyTorch Denoising Representation Autoencoder**: Compresses the 425-D content vector into 32-D L2-normalized latent embeddings using random block masking so partial user queries capture semantic cuisine similarity.
4. **Keras Multi-Task Content & Quality Network**: Jointly reconstructs content features and predicts quality & price tier on a 32-D normalized manifold (runs on TensorFlow backend when present, or PyTorch backend locally).
