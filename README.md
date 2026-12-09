# Week 2 — Prepare the Data

**YUVA Machine Learning Winter Internship · Week 2 submission**

Take the raw Titanic passenger data and turn it into something a model can learn from: no blanks, no text columns, no wildly different scales — and a separate test set that stays unseen until the end.

> **Task:** Clean and split the data for training.

| | |
|---|---|
| **Dataset** | Titanic — 891 passengers, 12 columns ([source CSV](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv), also committed in [`data/`](data/titanic.csv)) |
| **Target** | `Survived` — 0 = did not survive, 1 = survived (342 passengers, 38.4%) |
| **Notebook** | [`notebooks/ML_Internship_Week2.ipynb`](notebooks/ML_Internship_Week2.ipynb) — saves with all outputs and plots |
| **Report** | [`report/Week2_Prepare_the_Data_Report.pdf`](report/Week2_Prepare_the_Data_Report.pdf) · [`.docx`](report/Week2_Prepare_the_Data_Report.docx) |
| **Colab** | [Open in Google Colab](https://colab.research.google.com/drive/1KQKxb1BlZ_ACm6Iuxz2WOVUx42_-gUHH?usp=sharing) |

---

## The brief, and where each part is answered

| # | Requirement | Delivered as |
|---|---|---|
| 1 | Handle missing values, convert text to numbers, scale numeric columns — one line of explanation per step | `ColumnTransformer` with a median `SimpleImputer` + `StandardScaler` for `Pclass`/`Age`/`SibSp`/`Parch`, and a most-frequent `SimpleImputer` + `OneHotEncoder` for `Sex`. Written up in §4–§6 of the report |
| 2 | Split 80/20 and explain in ~80 words why we test on unseen data | `train_test_split(test_size=0.20, random_state=42, stratify=y)` → 712 / 179 rows. Explanation in §7 of the report |
| 3 | Choose the 5 features that matter most, with a reason for each | `Pclass`, `Sex`, `Age`, `SibSp`, `Parch` — reasoning in §3 of the report |
| 4 | 2–3 page Word/PDF with code, screenshots and the Colab link | [`report/Week2_Prepare_the_Data_Report.pdf`](report/Week2_Prepare_the_Data_Report.pdf) — 8 pages including figures and the full code listing |

---

## What the cleaning actually did

| Stage | Shape | Missing values |
|---|---|---|
| Raw passenger table | 891 × 12 | `Age` 177, `Cabin` 687, `Embarked` 2 |
| Five selected features | 891 × 5 | `Age` 177 |
| Training split (80%) | 712 × 5 | `Age` 137 |
| **Processed training set** | **712 × 6** | **0** |
| Testing split (20%) | 179 × 5 | `Age` 40 |
| **Processed testing set** | **179 × 6** | **0** |

The six columns are the four scaled numeric features (`Pclass`, `Age`, `SibSp`, `Parch`) plus the two one-hot columns for sex (`Sex_female`, `Sex_male`). All 891 passengers are kept — nothing was dropped.

```
num: median-impute → StandardScaler    →  Pclass, Age, SibSp, Parch
cat: most-frequent → OneHotEncoder     →  Sex  ⇒  Sex_female, Sex_male
                 └── ColumnTransformer ── one reusable object, fitted on X_train
```

The preprocessor is fitted with `fit_transform` on `X_train` and only `transform` on `X_test`, so the medians, means, standard deviations and category list never see a test row. That is what keeps the evaluation honest — fitting on the full dataset would leak test statistics into the preprocessing.

## What the features say about survival

| Feature | Survived | Did not survive | Gap |
|---|---|---|---|
| `Sex` | 0.742 female | 0.189 male | **+0.553** |
| `Pclass` | 0.630 (1st) | 0.242 (3rd) | **+0.388** |
| `Age` | 28.3 mean | 30.6 mean | −2.3 yrs |
| `SibSp` | 0.474 (with sibling/spouse) | 0.554 (alone) | −0.080 |
| `Parch` | 0.465 (with parent/child) | 0.330 (alone) | +0.135 |

Sex and passenger class carry clear signal; age and the family counts are weak on their own and would contribute mainly in combination.

### Plots from the notebook

| Survival rate by class | Survival rate by gender |
|---|---|
| ![](figures/01_survival_by_passenger_class.png) | ![](figures/02_survival_by_gender.png) |

| Age distribution by survival | Siblings/spouses by survival |
|---|---|
| ![](figures/03_age_distribution_by_survival.png) | ![](figures/04_siblings_spouses_by_survival.png) |

## Repository layout

```
ml-internship-week2/
├── notebooks/
│   └── ML_Internship_Week2.ipynb          # the work, with outputs and plots
├── report/
│   ├── Week2_Prepare_the_Data_Report.docx # submission document
│   └── Week2_Prepare_the_Data_Report.pdf  # same, as PDF
├── figures/                               # the four plots, extracted from the notebook
├── data/
│   └── titanic.csv                        # committed so the notebook runs offline
├── requirements.txt
└── README.md
```

## Run it

```bash
git clone https://github.com/jasminecilviya/ml-internship-week2.git
cd ml-internship-week2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/ML_Internship_Week2.ipynb
```

Everything is seeded with `random_state=42`, so the 712 / 179 split and every scaled value reproduce exactly. The notebook was written in Google Colab and uses `display()`, which needs IPython — it works in Jupyter, but outside IPython replace those calls with `print()`.

## Notes for Week 3

- `Fare` and `Embarked` were left out to respect the five-feature brief; `Embarked` has only 2 blanks and `Fare` is informative, so both are cheap additions.
- `Age` is imputed with one global median of the training set. Group-wise medians (by `Sex` × `Pclass`) would preserve more of its real variation.
- Nothing is persisted yet: Week 3 should fit on this same split, so save the arrays (`train_processed.csv`, `test_processed.csv`, `y_train.csv`, `y_test.csv`) or the pipeline itself (`joblib.dump`) and reuse it rather than rebuilding the preprocessing.
- Natural next comparison on this split: logistic regression against a tree-based model, scored on the untouched 179-row test set.

---

**Author:** Jasmine Cilviya J · YUVA Machine Learning Winter Internship, Week 2
