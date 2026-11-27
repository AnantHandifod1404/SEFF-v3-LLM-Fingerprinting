"""
SEFF v3 — Family Classification, Cross-Validation & Mahalanobis Open-Set Detection.
"""

from __future__ import annotations

import os
from collections import Counter
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from .entropy_extractor import FEATURE_NAMES, N_FEAT, extract_features


def get_family_label(name: str) -> str:
    """Map individual LLM checkpoints to architectural families."""
    name_low = str(name).lower()
    if "gpt2" in name_low:
        return "GPT"
    if "opt" in name_low:
        return "OPT"
    if "pythia" in name_low:
        return "PYTHIA"
    return "OTHER"


def build_classifiers(random_state: int = 42) -> dict:
    """Instantiate the three SEFF v3 benchmark classifiers."""
    return {
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=700,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.85,
            min_samples_leaf=2,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=12.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def _fit_mahalanobis_detector(X_sc: np.ndarray, y_enc: np.ndarray) -> dict:
    """Fit class centroids, regularized inverse covariance matrices, and 95th-pct thresholds."""
    centroids, cov_invs, thresholds = {}, {}, {}
    for lbl in np.unique(y_enc):
        cd = X_sc[y_enc == lbl]
        if len(cd) < 3:
            continue
        cen = cd.mean(axis=0)
        centroids[int(lbl)] = cen
        cov = np.cov(cd, rowvar=False) + np.eye(cd.shape[1]) * 1e-4
        cov_invs[int(lbl)] = np.linalg.inv(cov)
        dists = [mahalanobis(s, cen, cov_invs[int(lbl)]) for s in cd]
        thresholds[int(lbl)] = float(np.percentile(dists, 95))
    return {
        "centroids": centroids,
        "cov_invs": cov_invs,
        "thresholds": thresholds,
    }


def train_pipeline(
    df: pd.DataFrame,
    save_path: str | None = None,
    cv_folds: int = 7,
) -> dict:
    """
    Train SEFF v3 classifiers on a feature DataFrame (with 'model', 'split', and 18 feature columns),
    evaluate cross-validation and unseen test accuracy, fit open-set Mahalanobis detector,
    and optionally persist the complete artifact bundle via joblib.
    """
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    X_train = train_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_train_raw = train_df["model"].to_numpy()
    X_test = test_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_test_raw = test_df["model"].to_numpy()

    y_train_fam = np.array([get_family_label(n) for n in y_train_raw])
    y_test_fam = np.array([get_family_label(n) for n in y_test_raw])

    le = LabelEncoder().fit(np.concatenate([y_train_fam, y_test_fam]))
    y_tr = le.transform(y_train_fam)
    y_te = le.transform(y_test_fam)

    scaler = StandardScaler().fit(X_train)
    Xtr_sc = scaler.transform(X_train)
    Xte_sc = scaler.transform(X_test)

    counts = Counter(y_tr)
    valid_classes = [cls for cls, cnt in counts.items() if cnt >= 3]
    mask = np.isin(y_tr, valid_classes)
    Xtr_sc = Xtr_sc[mask]
    y_tr = y_tr[mask]

    skf = StratifiedShuffleSplit(n_splits=cv_folds, test_size=0.2, random_state=42)
    classifiers = build_classifiers(random_state=42)

    cv_summary = {}
    for name, clf in classifiers.items():
        scores = cross_val_score(clf, Xtr_sc, y_tr, cv=skf, scoring="accuracy")
        cv_summary[name] = {
            "scores": [float(s) for s in scores],
            "mean": float(scores.mean()),
            "std": float(scores.std()),
        }

    # Fit all classifiers on full training split so user can switch models in UI
    fitted_classifiers = {}
    test_metrics = {}
    for name, clf in classifiers.items():
        clf.fit(Xtr_sc, y_tr)
        fitted_classifiers[name] = clf
        preds = clf.predict(Xte_sc)
        test_metrics[name] = {
            "accuracy": float(accuracy_score(y_te, preds)),
            "report": classification_report(
                y_te, preds, target_names=le.classes_, output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(y_te, preds).tolist(),
        }

    best_name = max(cv_summary, key=lambda k: cv_summary[k]["mean"])
    best_clf = fitted_classifiers[best_name]

    feat_imp = {}
    if hasattr(best_clf, "feature_importances_"):
        feat_imp = {
            fn: float(imp)
            for fn, imp in zip(FEATURE_NAMES, best_clf.feature_importances_)
        }

    openset_detector = _fit_mahalanobis_detector(Xtr_sc, y_tr)

    bundle = {
        "best_classifier_name": best_name,
        "classifiers": fitted_classifiers,
        "scaler": scaler,
        "label_encoder": le,
        "feature_names": FEATURE_NAMES,
        "openset_detector": openset_detector,
        "cv_summary": cv_summary,
        "test_metrics": test_metrics,
        "feature_importances": feat_imp,
        "dataset_stats": {
            "n_train": int(len(Xtr_sc)),
            "n_test": int(len(Xte_sc)),
            "classes": list(le.classes_),
        },
    }

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(bundle, save_path, compress=3)

    return bundle


def load_artifacts(bundle_path: str) -> dict:
    """Load serialized SEFF v3 classifier bundle."""
    return joblib.load(bundle_path)


def predict_from_features(
    features: np.ndarray,
    bundle: dict,
    classifier_name: str | None = None,
) -> dict:
    """
    Predict LLM family, probability distribution, and Mahalanobis open-set novelty score
    from an 18-dimensional feature vector.
    """
    feat = np.asarray(features, dtype=np.float64).reshape(1, N_FEAT)
    scaler: StandardScaler = bundle["scaler"]
    le: LabelEncoder = bundle["label_encoder"]
    clf_name = classifier_name or bundle["best_classifier_name"]
    clf = bundle["classifiers"][clf_name]

    feat_sc = scaler.transform(feat)
    probs = clf.predict_proba(feat_sc)[0]
    pred_idx = int(np.argmax(probs))
    pred_family = str(le.inverse_transform([pred_idx])[0])
    confidence = float(probs[pred_idx])

    # Open-set Mahalanobis distance check
    osd = bundle["openset_detector"]
    min_d, best_lbl, threshold = np.inf, None, np.inf
    for lbl, cen in osd["centroids"].items():
        d = float(mahalanobis(feat_sc[0], cen, osd["cov_invs"][lbl]))
        if d < min_d:
            min_d = d
            best_lbl = lbl
            threshold = osd["thresholds"].get(lbl, np.inf)

    is_unknown = bool(min_d > threshold or confidence < 0.55)

    prob_map = {
        str(cls): float(p) for cls, p in zip(le.classes_, probs)
    }

    return {
        "predicted_family": pred_family,
        "confidence": confidence,
        "probabilities": prob_map,
        "classifier_used": clf_name,
        "mahalanobis_distance": float(min_d),
        "mahalanobis_threshold": float(threshold),
        "is_open_set_unknown": is_unknown,
        "features": {fn: float(val) for fn, val in zip(FEATURE_NAMES, feat[0])},
    }


def predict_from_efp(
    efp: np.ndarray,
    bundle: dict,
    classifier_name: str | None = None,
) -> dict:
    """Extract 18 SEFF v3 features from a raw EFP array and run inference."""
    features = extract_features(efp)
    result = predict_from_features(features, bundle, classifier_name=classifier_name)
    result["efp_length"] = int(len(efp))
    return result
