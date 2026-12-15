# Will the SpaceX Falcon 9 first stage land?

**Predicting SpaceX booster landings from launch data: collection, SQL, visual analytics and machine learning.**

[**▶ Interactive results page**](https://coyenlab.github.io/spacex-falcon9-landing-prediction/) · [Notebooks](#project-map)

![Python](https://img.shields.io/badge/Python-3.8-3776AB) ![pandas](https://img.shields.io/badge/pandas-data%20wrangling-150458) ![scikit--learn](https://img.shields.io/badge/scikit--learn-classification-F7931E) ![SQL](https://img.shields.io/badge/SQL-IBM%20Db2-052FAD) ![Plotly](https://img.shields.io/badge/Plotly-Dash-3F4F75) ![Folium](https://img.shields.io/badge/Folium-maps-77B829)

---

## Why this question

SpaceX lists a Falcon 9 launch at about **$62 million**. Other providers charge **$165 million or more**. Most of the gap comes from landing and reusing the first stage. If you can predict whether the first stage will land, you can estimate what a launch will really cost. A competitor bidding against SpaceX needs exactly that.

So the project asks two things:

1. **What drives a successful landing?** Launch site, orbit, payload, or simply experience?
2. **Can a model predict it** better than the obvious guess that "it lands"?

## What I found

> **Landing success is mostly a story of experience.** No first stage landed before 2014; by 2019, 90% did. Site, orbit and payload matter, but they are tangled up with time.

|  Finding | Evidence |
|---|---|
| **Success climbed fast** | 0% landed in 2010–2013, 83% in 2017, 90% in 2019 |
|  **Experience beats location** | At every site, later flights land more often. KSC LC-39A has the best record (77%), but it opened in 2017, after the early failures at Cape Canaveral |
|  **GTO is the hardest common orbit** | 14 of 27 landed (52%). The 100% and 0% orbits (ES-L1, GEO, HEO, SO) each rest on one launch |
|  **Heavy payloads are not riskier here** | Launches above ~7,000 kg mostly landed, but they are also the recent ones, so payload and time are confounded |
|  **A model helps, a little** | Logistic regression, SVM and KNN predict 15 of 18 test launches (83.3%), against 66.7% for always guessing "landed" |

## How good is the model, honestly?

| Model | Cross-validation (72 launches) | Test (18 launches) |
|---|---|---|
| Logistic regression | 84.6% | **83.3%** (15/18) |
| SVM | 84.8% | **83.3%** (15/18) |
| KNN | 84.8% | **83.3%** (15/18) |
| Decision tree | 88.9% | 77.8% (14/18) |
| *Baseline: always "landed"* | – | *66.7% (12/18)* |

The three best models tie, and the gap to the decision tree is a single launch. With only 18 test launches, the 95% interval for 15 of 18 runs from about 61% to 94%. So **the honest conclusion is that landing is predictable, but this data cannot rank the models.** I'd pick logistic regression because it is the simplest of the three and easy to explain.

The confusion matrix shows the models never miss a real landing but call 3 of the 6 failures landings. They are optimistic, which a bidder would read as "sometimes expects SpaceX to be cheaper than it is".

## Approach

```mermaid
flowchart LR
    A[SpaceX REST API] --> C[Clean & label<br/>90 Falcon 9 launches]
    B[Wikipedia launch tables<br/>BeautifulSoup] --> C
    C --> D[EDA<br/>SQL · seaborn]
    C --> E[Interactive analytics<br/>Folium · Plotly Dash]
    C --> F[Features<br/>83 one-hot columns]
    F --> G[GridSearchCV, 10-fold<br/>LR · SVM · Tree · KNN]
    G --> H[Test vs. baseline]
```

- **Data collection:** REST calls that resolve booster, launch pad, payload and landing details for each launch; web scraping of a fixed Wikipedia revision so results are repeatable
- **Wrangling:** kept Falcon 9 only, imputed 5 missing payload masses, turned 8 landing-outcome categories (drone ship, ground pad, ocean; success, failure or none) into a binary label
- **Exploration:** 10 SQL queries on IBM Db2; scatter, bar and trend charts; a Folium map measuring distances from the pad to the coast, highway, railway and nearest city; a Dash app with a site filter and a payload slider
- **Modelling:** standardized features, 72/18 split, grid search with 10-fold cross-validation, evaluation with accuracy, confusion matrix, Jaccard and F1, always compared with the majority-class baseline

## Project map

| Step | Notebook / file | Highlights |
|---|---|---|
| 1 | [`notebooks/01-Data Collection API Lab.ipynb`](notebooks/01-Data%20Collection%20API%20Lab.ipynb) | SpaceX API v4, `json_normalize`, ID lookups |
| 2 | [`notebooks/02-Data Collection with Web Scraping lab.ipynb`](notebooks/02-Data%20Collection%20with%20Web%20Scraping%20lab.ipynb) | BeautifulSoup, 121 launch rows |
| 3 | [`notebooks/03-Data Wrangling lab.ipynb`](notebooks/03-Data%20Wrangling%20lab.ipynb) | Outcome → `Class` label |
| 4 | [`notebooks/04-EDA with SQL lab.ipynb`](notebooks/04-EDA%20with%20SQL%20lab.ipynb) | Aggregates, subqueries, date filters |
| 5 | [`notebooks/05-EDA with Visualization lab.ipynb`](notebooks/05-EDA%20with%20Visualization%20lab.ipynb) | Trend and category charts, one-hot encoding |
| 6 | [`notebooks/06-Interactive Visual Analytics with Folium lab.ipynb`](notebooks/06-Interactive%20Visual%20Analytics%20with%20Folium%20lab.ipynb) | Marker clusters, proximity lines |
| 7 | [`src/07-spacex_dash_app.py`](src/07-spacex_dash_app.py) | Dropdown + range slider + callbacks |
| 8 | [`notebooks/08-Machine Learning Prediction lab.ipynb`](notebooks/08-Machine%20Learning%20Prediction%20lab.ipynb) | Four tuned classifiers, comparison |
| | [`docs/index.html`](docs/index.html) | Interactive results page (GitHub Pages) |

## Run it yourself

```bash
git clone https://github.com/coyenlab/spacex-falcon9-landing-prediction.git
cd spacex-falcon9-landing-prediction
pip install -r requirements.txt
jupyter notebook                 # run notebooks 01 → 08 in order
python src/07-spacex_dash_app.py # dashboard at http://127.0.0.1:8050
```

- The dash app reads `data/07-spacex_launch_dash.csv` and can be started from any folder.
- Notebook 04 needs an IBM Db2 instance: load `data/Spacex.csv` into a table named `SPACEXTBL` and connect with your own credentials (`%sql ibm_db_sa://USER:PASSWORD@HOST:PORT/bludb?security=SSL`).
- The results page needs nothing installed: open `docs/index.html` in a browser.

## Data notes and limitations

- **Course datasets.** For consistent answers, notebooks 03, 05 and 08 load IBM's hosted copies of the API data. The live API has changed since (it now calls the Cape Canaveral pad `CCSFS SLC 40`), so re-running notebook 01 may give slightly different rows.
- **Two launch sets.** Modelling uses 90 launches (66.7% landed). The map and dashboard use a 56-launch file (42.9% landed) that also labels differently: it counts controlled ocean landings as failures, and it marks CRS-7, lost in flight, as a landing.
- **Small sample.** 18 test launches cannot separate the models; repeated or nested cross-validation would give a firmer comparison.
- **Label choice.** Launches with no landing attempt count as 0, which mixes failed landings with flights where the booster was never meant to come back.

## What I'd do next

- Re-evaluate with **nested, repeated cross-validation** and a **time-based split** (train on early launches, test on later ones). On that split, "always landed" already scores 83%, which is the real bar to beat.
- Separate **"no attempt"** from **"attempted and failed"** and model only attempted landings.
- Report **feature importance** to show how much of the signal is simply flight number.

## Tech stack

Python · pandas · NumPy · requests · BeautifulSoup · SQL (IBM Db2, ipython-sql) · matplotlib · seaborn · Folium · Plotly Dash · Plotly.js · scikit-learn

## Credits

Built for the [IBM Data Science Professional Certificate](https://www.coursera.org/professional-certificates/ibm-data-science) (Applied Data Science Capstone). Lab templates and datasets © IBM Corporation; lab authors include Joseph Santarcangelo, Yan Luo, Nayef Abou Tayoun and Lakshmi Holla. Launch data from the [SpaceX REST API](https://github.com/r-spacex/SpaceX-API) and Wikipedia.
