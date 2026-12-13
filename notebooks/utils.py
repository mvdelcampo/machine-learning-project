"""
Feature engineering and preprocessing shared by notebooks 02, 03 and 04.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Antibiotic families (CIP is the target, so it is not a feature)
BETA_LACTAMS = ["AMX/AMP", "AMC", "CZ", "FOX", "CTX/CRO", "IPM"]
QUINOLONES = ["ofx", "Acide nalidixique"]
OTHER_ANTIBIOTICS = ["GEN", "AN", "C", "Co-trimoxazole", "Furanes", "colistine"]
ANTIBIOTICS = BETA_LACTAMS + QUINOLONES + OTHER_ANTIBIOTICS

SPECIES = ["Souches"]
FAMILY_COUNTS = ["n_R_beta", "n_R_quinolone", "n_R_other"]

PATIENT_CATEGORICAL = ["Gender"]
PATIENT_BINARY = ["Diabetes", "Hypertension", "Hospital_before"]
PATIENT_NUMERIC = ["Age", "Infection_Freq"]

# Feature sets compared in notebook 03
FEATURE_SETS = {
    "set_1": {
        "categorical": ANTIBIOTICS + SPECIES,
        "binary": [],
        "numeric": FAMILY_COUNTS,
    },
    "set_2": {
        "categorical": ANTIBIOTICS + SPECIES + PATIENT_CATEGORICAL,
        "binary": PATIENT_BINARY,
        "numeric": FAMILY_COUNTS + PATIENT_NUMERIC,
    },
}


def add_family_counts(X):
    """
    Add the number of resistant (R) antibiotics of each family.
    """
    X = X.copy()
    X["n_R_beta"] = (X[BETA_LACTAMS] == "R").sum(axis=1)
    X["n_R_quinolone"] = (X[QUINOLONES] == "R").sum(axis=1)
    X["n_R_other"] = (X[OTHER_ANTIBIOTICS] == "R").sum(axis=1)
    return X


def make_preprocessor(feature_set, scale=False):
    """
    Preprocessor for one feature set (use inside a Pipeline).

    - categorical: one-hot encoding (`I` is its own category; Gender gets one column)
    - binary 0/1 variables: unchanged
    - numeric: median imputation (Infection_Freq) and, if scale=True, standardisation
    """
    cols = FEATURE_SETS[feature_set]
    numeric_steps = [SimpleImputer(strategy="median")]
    if scale:
        numeric_steps.append(StandardScaler())

    transformers = [
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
         cols["categorical"]),
        ("num", make_pipeline(*numeric_steps), cols["numeric"]),
    ]
    if cols["binary"]:
        transformers.append(("bin", "passthrough", cols["binary"]))

    return ColumnTransformer(transformers).set_output(transform="pandas")
