<p align="center">
    <img src="https://beyondeducation.es/wp-content/uploads/2024/02/CUNEF-UNI50.png" width="500">
</p>


<h1 align="center"><b>Final Assignment - Machine Learning</b></h1>
<h2 align="center">M2026-27 - Master in Data Science and Artificial Intelligence</h2>

| Full name | CUNEF email |
|---|---|
| Melanie Álvarez | melanie.alvarez@cunef.edu |
| María Victoria del Campo | victoria.delcampo@cunef.edu |
| Alicia Plaza | alicia.plaza@cunef.edu |

**GitHub repository:** https://github.com/mvdelcampo/machine-learning-project

# **1. Business Problem Description**

Antimicrobial resistance (AMR) is a global public health problem, it reduces therapeutic
options and complicates clinical decision-making, especially in emergency healthcare
settings. Ciprofloxacin (CIP) is a widely used fluoroquinolone antibiotic for treating various bacterial infections, particularly certain urinary tract infections. According to the European Centre for Disease Prevention and Control (ECDC), **30% of invasive *Escherichia coli* isolates in Spain were resistant to fluoroquinolones in 2024**, compared with the EU/EEA average of 22.5%, highlighting the relevance of investigating resistance to this antibiotic class.


### **Shortcomings of the current solution**

The conventional method for determining ciprofloxacin resistance is the antibiogram (culture and antibiotic susceptibility testing), which typically takes 48–72 hours (Wenzler et al., 2023). During this period, clinicians may need to prescribe empirical treatment without knowing whether the bacterial isolate is resistant to ciprofloxacin, potentially leading to ineffective therapy and delayed appropriate treatment. 

### **Opportunity and use case**

Machine Learning can estimate ciprofloxacin resistance from the susceptibility results of other antibiotics, the bacterial species and patient characteristics.

The model gives each bacterium a score between 0 and 1. A higher score means the bacterium looks more like the resistant ones in our data. The idea is that a laboratory could use this score to decide **which bacteria to test for ciprofloxacin first**. That test (the ciprofloxacin susceptibility test) is the one that gives the real answer. Bacteria with a high score would go first, so the likely resistant ones are confirmed earlier.

This is only an idea. We have not shown that it works, and the score is not meant for choosing the treatment. The antibiogram always has the final word.

Because the data are synthetic, we treat the project as a benchmark: build the model without leakage and report an honest result.

### **Limitations and previous work** 

Wishal and Sahara, *Predicting Multi-Drug Resistance in Bacterial Isolates Through Performance Comparison and LIME-based Interpretation of Classification Models*, used the same synthetic dataset to predict multidrug resistance (MDR), comparing five Machine Learning models (LR, RF, AdaBoost, XGBoost, LightGBM) and achieving performance metrics close to 99%. However, they used antibiotic resistance results both to define MDR target and as predictors, creating a risk of **target leakage** and making the problem almost deterministic and of little real predictive value.

Our limitations about the opportunity are the following:

- **Same panel.** Ciprofloxacin is tested together with the other antibiotics. The score only helps if some results come out earlier than the ciprofloxacin one. 
- **Rapid tests.** Faster methods exist. A 2021 review gives 48–96 hours as the standard time and says many rapid methods report in 6–24 hours (Front. Med. 2021), but they need special equipment and are not available everywhere. 

### **Research question and technical formulation**
> ***Can the resistance status of ciprofloxacin be estimated from the susceptibility profiles of other antibiotics, bacterial species, and patient clinical features?***

- **Learning paradigm:** supervised binary classification
- **Target (y):** `CIP`, with **R (Resistant) = 1** and **S (Susceptible) = 0** for this initial definition.
- **Candidate features (X):** results from the remaining **14 antibiotics**, plus `Age`, `Gender`, `Souches`, `Diabetes`, `Hypertension`, `Hospital_before`, `Infection_Freq`.
- **Leakage guard:** neither `CIP` nor any feature calculated from CIP (such as MDR labels that include CIP) may enter X.

### **Bibliographic Reference**

- Wenzler et al. (2023). Antimicrobial susceptibility testing: An updated primer for clinicians in the era of antimicrobial resistance: Insights from the Society of Infectious Diseases Pharmacists.
https://accpjournals.onlinelibrary.wiley.com/doi/10.1002/phar.2781

# **2. Data Source**

The dataset is the **Multi-resistance antibiotic susceptibility** dataset attributed to A. Hosni on Kaggle. The source file is downloaded from `https://www.kaggle.com/datasets/adilimadeddinehosni/multi-resistance-antibiotic-susceptibility/data`.

***Advantages:*** The dataset contains 10,710 bacterial isolates, including susceptibility results for 15 antibiotics and relevant clinical characteristics. Its size and variety of features make it suitable for investigating cross-resistance patterns and developing a binary classification model to predict ciprofloxacin resistance. Additionally, it is publicly available, supporting reproducibility.

***Disadvantages:*** The dataset is synthetic and simulates data from only one healthcare facility and includes a limited number of bacterial species, reducing its generalizability to real clinical environments. It also contains missing values, inconsistent categories, and limited clinical information.


# **3. Data Preparation**

Done in `01_EDA.ipynb`. The raw file has 10,710 rows and 27 columns, with messy values (`R`, `r`, `Intermediate`, `?`, `missing`) and typos in the species names. After cleaning we have **9,126 isolates and 22 columns**: 7,790 susceptible (85.4%) and 1,336 resistant (14.6%).

**Rows removed**

| Step | Rows removed | Left |
|---|---|---|
| Raw file | | 10,710 |
| Empty records (only an ID) | 753 | 9,957 |
| Antibiotic results but no species or patient data | 10 | 9,947 |
| Repeated records (all columns equal except `ID`) | 671 | 9,276 |
| Isolates with CIP = I | 150 | 9,126 |

The duplicate check ignores `ID` on purpose, because IDs are unique and it would find nothing.

**What we did with `I` (intermediate)**

- In CIP, `I` is neither S nor R, so it cannot be part of a binary target. The 150 isolates also look strange (about 6.9 of their other 14 antibiotics are also `I`), more like a recording pattern than real bacteria, so we removed them. The consequence is that the model says nothing about isolates reported as `I`.
- In the other antibiotics we keep `I` as its own category, because it does not sit between S and R.

**Dropped columns:** `ID` (no information), `Name`, `Email`, `Address` (personal data, unrelated to resistance), `Collection_Date` (only 10 valid values and 22% invalid, so no temporal split was possible) and `Notes` (generic filler text).

**Data dictionary** (clean data, `data/bacteria_clean.csv`)

| Variable | Meaning | Values |
|---|---|---|
| `Age` | Age in years | 0–90 |
| `Gender` | Sex | F, M |
| `Souches` | Bacterial species | 9 species |
| `Diabetes`, `Hypertension`, `Hospital_before` | Has the condition / previous hospital stay | 0, 1 |
| `Infection_Freq` | Frequency of infections reported | 0 Never, 1 Rarely, 2 Regularly, 3 Often (some missing) |
| Beta-lactams: `AMX/AMP`, `AMC`, `CZ`, `FOX`, `CTX/CRO`, `IPM` | Amoxicillin/ampicillin, amoxicillin-clavulanic acid, cefazolin, cefoxitin, cefotaxime/ceftriaxone, imipenem | R, S, I |
| Quinolones: `Acide nalidixique`, `ofx` | Nalidixic acid, ofloxacin | R, S, I |
| Others: `GEN`, `AN`, `C`, `Co-trimoxazole`, `Furanes`, `colistine` | Gentamicin, amikacin, chloramphenicol, co-trimoxazole, nitrofurans, colistin | R, S, I |
| `CIP` | Ciprofloxacin (**target**) | R = 1, S = 0 |

R = resistant, S = susceptible, I = intermediate.

# **4. Technical Approach**

**Metric.** Only 14.6% of the isolates are resistant, so accuracy is useless: a model that always says "susceptible" gets 85.4%. Our main metric is **average precision (AP)**, which measures how well the model ranks resistant isolates above susceptible ones. A random model scores 0.146 (the share of resistant isolates). We also report ROC-AUC, recall, precision and **F2**, which counts recall twice as much as precision, because missing a resistant isolate is worse than a false alarm.

**Split.** 75% train (6,844 isolates) and 25% test (2,282). Inside train we use stratified 5-fold cross-validation by `CIP`, with the same folds for every model. The test set is used once, at the very end for model evaluation.

**No leakage.** `CIP` never enters X. One-hot encoding, imputation and scaling are done inside pipelines fitted on the training folds only, and the decision threshold is chosen on training data too.

# **5. Exploration and Features**

Notebooks `01_EDA` and `02_Feature_Engineering`. What we found:

- **Species matters**: *E. coli* is 61% of the data and 18.6% of its isolates are resistant.
- **Beta-lactams matter most**: The more beta-lactams an isolate resists, the more likely it resists CIP (from 7.8% with none to 21.9% with all six).
- **Quinolones barely help**: Even though they are the same family as CIP, they showed little relationship with the target. In real data we would expect the opposite, so we see it as a sign of the synthetic data.
- **Patient variables**: (age, gender, diabetes, hypertension, previous hospital stay) show no relation with CIP.

We created three features, the number of resistant results in each family: `n_R_beta` (0–6), `n_R_quinolone` (0–2) and `n_R_other` (0–6).

Additionally, we compared two feature sets: `set_1` (14 antibiotics + species + the 3 counts, 54 columns) and `set_2` (`set_1` + patient variables, 60 columns), based on the results from the EDA.

# **6. Modelling**

In notebook `03_Modelling`, we used three algorithms from different families: logistic regression, random forest and XGBoost.

| Model (5-fold CV on train) | AP | F2 |
|---|---|---|
| Dummy, flag everyone as resistant | 0.146 | 0.462 |
| Logistic regression, default | 0.243 | 0.030 |
| Logistic regression, tuned | 0.244 | 0.471 |
| Random forest, tuned | 0.241 | 0.443 |
| XGBoost, tuned | 0.241 | 0.460 |

How we got there:

1. **Baseline.** The default logistic regression beats chance, but with threshold 0.5 it almost never predicts "resistant" (recall 0.02).
2. **Variables.** Adding patient variables (`set_2`) did not improve any model, so we kept `set_1`.
3. **Imbalance.** Class weights raised recall from 0.02 to 0.69 without losing AP, so we used them. We discarded SMOTE because our features are one-hot.
4. **Tuning.** Grid search for logistic regression and random search for the other two, always on the same folds. The tuning was then repeated with Optuna, which performs Bayesian optimization, to verify whether performance was limited by the data rather than by the hyperparameter search. We did not identify any configuration that improved on the original results, so the initial configuration was retained as the simplest model with equivalent performance. 

**Final model:** logistic regression, `set_1`, balanced class weights, C = 0.1. The three tuned models are practically tied, and the differences are smaller than the variation between folds, so we chose the simplest one, which is also the easiest to interpret.

**Threshold:** 0.428, the value that maximises F2 on out-of-fold training predictions.

# **7. Final Evaluation**

In notebook `04_Final_Evaluation`, we scored the 2,282 test isolates once, with the model and threshold already fixed.

| Metric | Value | 95% interval |
|---|---|---|
| Average precision | 0.262 | 0.231–0.300 |
| ROC-AUC | 0.674 | 0.643–0.703 |
| Recall | 0.823 | 0.781–0.862 |
| Precision | 0.192 | 0.183–0.201 |
| F2 | 0.497 | 0.473–0.519 |

AP is 0.262 against 0.146 for a random model, which is 1.8 times better, with no sign of overfitting (the CV value was 0.244).

**In practice**, out of 1,000 isolates, 146 are resistant. The model flags 628: 120 are really resistant and 508 are false alarms. It misses 26. So there are about 5 alerts for each resistant isolate found, and 81% of the alerts are false.

**Why it works only partly:**

- The model is mostly a **species detector**. It flags 93% of the *E. coli* isolates, which is why recall is high, but for all the other species together it finds only 29% of the resistant isolates.
- The most important variables are the species and the beta-lactam results. The quinolones are almost irrelevant.

# **8. Conclusions**

**Can ciprofloxacin resistance be estimated from the other results? Partly.** The model is better than chance (1.8 times) and catches 82% of the resistant isolates, but with many false alarms, and it is far from the 99% of the previous work, which came from target leakage.

- The data seem to have a ceiling at around AP 0.24: the three algorithms end up in the same place.
- Part of the signal is probably not real (species base rates and the `I` results).
- We would not use it in a real hospital. The data is synthetic and the model has never been tested on external data.
- The use case (using the score to decide which bacteria to test for ciprofloxacin first) is an idea we have not demonstrated.

# **9. How to Run It**

```
machine-learning-project/
├── data/                  data files (not in the repo)
├── notebooks/             01_EDA, 02_Feature_Engineering, 03_Modelling, 04_Final_Evaluation, utils.py
├── models/                results and fitted model
└── readme.md
```

1. Download `Bacteria_dataset_Multiresictance.csv` from Kaggle (link in section 2) and put it in `data/`.
2. Run the notebooks in order, from the `notebooks/` folder: `01` → `02` → `03` → `04`.




