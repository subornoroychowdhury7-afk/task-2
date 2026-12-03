# Project Plan & Execution Schedule — Task 2: Restaurant Recommendation System

**Project:** Cognifyz Technologies — Machine Learning Internship (Task 2)  
**Objective:** Build, evaluate, and present a production-grade content-based restaurant recommendation system driven by user preferences using `Dataset .csv` (9,551 restaurants across 15 countries and 141 cities).

---

## Structured Project Schedule & Timeline

| Phase | Milestone / Task | Key Deliverables | Planned Effort | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Environment & Data Discovery** | Set up Python 3.12 virtual environment (`.venv`), install ML/DL & visualization libraries (`scikit-learn`, `PyTorch`, `Keras`, `Jupyter/Notebook`, `python-pptx`), register Jupyter kernel (`task2-ml`), and audit `Dataset .csv` schema, encoding, and anomalies. | `.venv/`, `requirements.txt`, Data Quality Audit | Day 1 (2 hrs) | Completed |
| **Phase 2: Data Cleaning & Preprocessing** | Fix UTF-8 mojibake in `City`/`Cuisines`/`Currency`, preserve all 9,551 records by creating explicit missingness flags (`Cuisines_Missing`, `Is_Rated`, `Cost_Was_Zero`, `Coords_Valid`), impute missing values contextually, compute within-currency normalized cost, and compute Bayesian credibility-weighted ratings. | Preprocessed Feature Table & Pipeline | Day 1–2 (3 hrs) | Completed |
| **Phase 3: Recommendation Criteria & Feature Engineering** | Define multi-criteria scoring signals (Cuisine TF-IDF, Ordinal Price Tier & Cost Percentile, City/Country Location, Service Constraints: Table Booking & Online Delivery, Bayesian Quality) and design strict train/validation splitting prior to feature fitting. | Feature Engineering Module (`restaurant_recommender.py`) | Day 2 (3 hrs) | Completed |
| **Phase 4: Content-Based Filtering & Deep Learning Models** | Implement and compare 4 approaches: (1) Popularity Baseline, (2) `scikit-learn` Weighted Multi-Criteria TF-IDF Cosine + K-Means/PCA segmentation, (3) `PyTorch` Denoising Autoencoder (32-D latent culinary embeddings), and (4) `Keras` Multi-Task Content & Quality Network. Add brand-diversity deduplication. | Multi-Model Recommender Engine (`restaurant_recommender.py`) | Day 3–4 (5 hrs) | Completed |
| **Phase 5: User Testing & Quantitative Evaluation** | Test across 7 realistic user preference personas + iconic seed restaurants ("More Like This"). Evaluate with Cuisine Hit Rate@K, Cuisine Jaccard@K, Price Alignment@K, Constraint Match@K, NDCG@K, Intra-List Diversity (ILD), Coverage, Mean Rating, and Latency. | Quantitative Benchmark & Ablation Study | Day 4 (3 hrs) | Completed |
| **Phase 6: Notebook & Colab Storytelling** | Build and execute `Task_2_Restaurant_Recommendation.ipynb` with Google Colab & local Jupyter compatibility, step-by-step markdown storytelling, rich inline Matplotlib/Seaborn charts, and final Q&A / Findings summary. | `Task_2_Restaurant_Recommendation.ipynb` (Executed) | Day 5 (3 hrs) | Completed |
| **Phase 7: Executive Presentation & QA** | Create simple-language, visually polished `.pptx` slide deck (`Task_2_Restaurant_Recommendation_Presentation.pptx`) with real data charts, run automated `pytest` verification suite, and finalize `README.md`. | `.pptx` Deck, `tests/test_recommender.py`, `README.md` | Day 5 (3 hrs) | Completed |

---

## Tooling Stack

- **Core Python & Data:** Python 3.12.9, `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`
- **Classical ML & NLP Similarity:** `scikit-learn 1.9.1` (`TfidfVectorizer`, `OneHotEncoder`, `MinMaxScaler`, `cosine_similarity`, `NearestNeighbors`, `KMeans`, `PCA`)
- **Deep Learning & Neural Embeddings:** `PyTorch 2.15.0+cpu` (Denoising Representation Autoencoder), `Keras 3.15.1` (Multi-Task Content & Quality Network; uses `PyTorch` backend locally and `TensorFlow` natively on Google Colab)
- **Visualization & Notebooks:** `matplotlib 3.11.2`, `seaborn 0.13.2`, `notebook 7.6.5`, `jupyterlab 4.6.7`, `ipykernel 7.4.0`, `nbconvert 7.17.2` (compatible with both **Jupyter Notebook** and **Google Colab**)
- **Documentation & Testing:** `python-pptx 1.0.2`, `pytest 9.2.0`
