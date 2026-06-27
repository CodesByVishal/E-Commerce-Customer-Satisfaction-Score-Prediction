# E-Commerce Customer Satisfaction Score Prediction (Shopzilla)

**Author:** Vishal Kumar Singh
**Institution:** AlmaBetter — M.Sc. Data Science
**Year:** 2026
**Contribution:** Individual
**GitHub:** https://github.com/CodesByVishal/E-Commerce-Customer-Satisfaction-Score-Prediction

---

## Project Overview

Artificial Neural Network that predicts a customer's CSAT score (1–6 scale) from 85,907 Shopzilla customer service interaction records. Only 30% of customers complete CSAT surveys voluntarily; this model scores all 100% of interactions — enabling proactive intervention before dissatisfied customers churn.

---

## Dataset — Shopzilla Customer Service Interactions

| Property | Detail |
|---|---|
| Records | 85,907 customer service interactions |
| Original columns | 20 |
| Columns used | 17 (3 dropped as irrelevant) |
| Target | CSAT Score (1–6 ordinal scale) |
| Missing values | None in retained columns |
| Survey completion | ~30% (selection bias) |

**Dropped columns:**
- `Unique_ID` — row counter, no predictive value
- `Order_ID` — unique key, not learnable
- `Customer_Remark` — unstructured free text (NLP out of scope for this phase)

**Key features retained:** Channel_Name, Category, Sub_Category, Response_Time, Agent_Name, Agent_Shift, Customer_City

---

## EDA Key Findings

| Finding | Detail |
|---|---|
| Most common channel | Inbound (customers call proactively when frustrated) |
| Most common issue | Product delivery problems (often outside agent control) |
| Strongest CSAT driver | Response time — fast response = significantly higher CSAT |
| Best channel by CSAT | Chat and Email outperform Inbound on avg CSAT |
| CSAT distribution | Bimodal — peaks at 1–2 (very unhappy) and 5–6 (very satisfied) |
| Most frequent single score | CSAT 5 |

---

## Data Preprocessing

| Step | Method | Reason |
|---|---|---|
| Drop irrelevant cols | Remove Unique_ID, Order_ID, Customer_Remark | No learnable signal |
| Nominal encoding | `pd.get_dummies()` on Channel_Name, Category, Sub_Category | No false ordinal relationships |
| Ordinal encoding | `LabelEncoder` on Shift, Manager_Level | Natural order exists |
| Numeric scaling | `StandardScaler` on Response_Time, Agent_Tenure | Equal feature scale for ANN |
| Train/test split | 80/20, `stratify=y`, `random_state=42` | Preserve class proportions |
| Class weights | `compute_class_weight()` | Handle CSAT score frequency imbalance |

---

## ANN Architecture

```
Input (17 features after encoding)
Dense(256, LeakyReLU) → Dropout(0.3)
Dense(128, LeakyReLU) → Dropout(0.3)
Dense(64,  LeakyReLU) → Dropout(0.2)
Dense(6,   Softmax)    → CSAT classes 1–6
```

**Configuration:**

| Parameter | Value |
|---|---|
| Optimizer | Adam (lr=0.001) |
| Loss | categorical_crossentropy |
| Batch size | 32 |
| Callbacks | EarlyStopping (patience=5) + ReduceLROnPlateau (factor=0.5) |

**Why LeakyReLU?** Prevents dead neurons — allows small negative gradient for inputs below zero, unlike standard ReLU which zeros out negative inputs and can permanently deactivate neurons.

---

## Model Performance

| CSAT Score | Predictability | Reason |
|---|---|---|
| 1 and 6 | Highest F1 | Most distinct interaction patterns (extreme cases clearest) |
| 5 | Good | Most frequent class, well-represented |
| 3 and 4 | Lowest F1 | Middle-range ambiguity — even humans disagree |

- Model substantially outperforms majority-class baseline (always predict CSAT 5 = ~25% accuracy)
- Response_Time confirmed as top feature predictor — consistent with EDA

---

## Business Strategy

| Strategy | Action | Trigger |
|---|---|---|
| Service Recovery | Auto-escalate to senior agent + proactive outreach | Predicted CSAT 1 or 2 |
| Response Time | Staff Inbound peak hours; target <60 min first response | EDA + model confirm response time = top driver |
| Channel Shift | Route non-urgent queries to Chat first | Chat achieves higher CSAT than Inbound |
| Agent Coaching | Flag bottom-quartile agents by predicted CSAT risk | Per-agent model output analysis |

---

## Tech Stack

```
Python | TensorFlow / Keras | Pandas | NumPy | Scikit-learn | Matplotlib | Seaborn
ANN | LeakyReLU | Dropout | StandardScaler | LabelEncoder | class_weight
```

---

## Repository Contents

```
E-Commerce-Customer-Satisfaction-Score-Prediction/
├── DL_Capstone_eCommerce_Customer_Service_Satisfaction.ipynb  # Main notebook
├── Customer_support_data.csv                                   # Shopzilla dataset (85,907 rows)
└── ECommerce_CSAT_Presentation.pptx                           # Presentation (12 slides)
```

---

## How to Run

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
jupyter notebook DL_Capstone_eCommerce_Customer_Service_Satisfaction.ipynb
```

---

*AlmaBetter M.Sc. Data Science | 2026 | Vishal Kumar Singh*
