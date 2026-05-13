"""
ml_engine.py
────────────
Self-contained ML engine.  Imported by api.py.
No user-input prompts — all I/O goes through method arguments.
"""
import io
import os
import sys
import uuid
import hashlib
import datetime
import warnings
import urllib.request

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
from pymongo import MongoClient

try:
    from PIL import Image
    import imagehash
    IMAGE_SUPPORT = True
except ImportError:
    IMAGE_SUPPORT = False

warnings.filterwarnings("ignore")

# ── Constants ──────────────────────────────────────────────────────────────────
STATIC_FEATURES = [
    "has_profile_pic", "username_len", "username_has_number",
    "full_name_len", "is_private", "bio_len", "has_external_url",
    "posts_count", "followers_count", "following_count",
]
DYNAMIC_FEATURES = STATIC_FEATURES + ["image_similarity_score"]
FAKE_THRESHOLD   = 50.0
PHASH_SIZE       = 8
TRAIN_CSV_PATH   = os.path.join(os.path.dirname(__file__), "train.csv")


# ══════════════════════════════════════════════════════════════════════════════
class MLEngine:
    """
    Initialise once at server startup.
    Call  engine.predict(...)  per request.
    """

    def __init__(self, mongo_uri: str, db_name: str, collection_name: str):
        self.mongo_uri       = mongo_uri
        self.db_name         = db_name
        self.collection_name = collection_name
        self.client          = None
        self.collection      = None
        self.static_models   = []

        self._connect()
        self._train_static()

    # ── Setup ──────────────────────────────────────────────────────────────────
    def _connect(self):
        self.client     = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=8000)
        self.client.server_info()
        self.collection = self.client[self.db_name][self.collection_name]

    def _train_static(self):
        df      = pd.read_csv(TRAIN_CSV_PATH)
        X       = df[STATIC_FEATURES].values.astype(float)
        y       = df["fake"].values.astype(int)
        scaler  = MinMaxScaler()
        Xs      = scaler.fit_transform(X)
        np.random.seed(42)
        models  = []
        for i in range(2):
            idx    = np.random.choice(len(Xs), size=int(len(Xs) * 0.85), replace=True)
            Xb, yb = Xs[idx], y[idx]
            nb = GaussianNB(); nb.fit(Xb, yb)
            models.append((f"Static-NaiveBayes-{i+1}", nb, scaler))
            dt = DecisionTreeClassifier(max_depth=6, min_samples_split=4, random_state=i * 7)
            dt.fit(Xb, yb)
            models.append((f"Static-DecisionTree-{i+1}", dt, scaler))
        self.static_models = models

    # ── Feature extraction ─────────────────────────────────────────────────────
    @staticmethod
    def extract_features(username: str, pd_sub: dict) -> dict:
        pic_url  = (pd_sub.get("profilePicUrl") or "")
        bio      = (pd_sub.get("biography")     or "")
        ext_url  = (pd_sub.get("externalUrl")   or "")
        fullname = (pd_sub.get("fullName")       or "")
        return {
            "has_profile_pic"    : 1 if pic_url.strip() else 0,
            "username_len"       : len(username),
            "username_has_number": int(any(c.isdigit() for c in username)),
            "full_name_len"      : len(fullname),
            "is_private"         : int(bool(pd_sub.get("isPrivate", False))),
            "bio_len"            : len(bio),
            "has_external_url"   : 1 if ext_url.strip() else 0,
            "posts_count"        : int(pd_sub.get("postsCount", 0)     or 0),
            "followers_count"    : int(pd_sub.get("followersCount", 0) or 0),
            "following_count"    : int(pd_sub.get("followsCount", 0)   or 0),
        }

    # ── Dynamic training ───────────────────────────────────────────────────────
    def _train_dynamic(self):
        data = list(
            self.collection.find(
                {"fake": {"$exists": True}, "profileData": {"$exists": True}},
                {"username": 1, "profileData": 1, "fake": 1,
                 "image_similarity_score": 1, "_id": 0}
            ).sort("_id", -1)
        )
        if not data:
            return None

        rows = []
        for doc in data:
            feats = self.extract_features(
                doc.get("username", ""), doc.get("profileData", {}) or {}
            )
            feats["image_similarity_score"] = float(
                doc.get("image_similarity_score", 0.0) or 0.0
            )
            feats["fake"] = int(doc.get("fake", 0))
            rows.append(feats)

        df_dyn = pd.DataFrame(rows)
        for col in DYNAMIC_FEATURES + ["fake"]:
            if col not in df_dyn.columns:
                df_dyn[col] = 0
        df_dyn = df_dyn.dropna(subset=DYNAMIC_FEATURES + ["fake"])
        if len(df_dyn) == 0:
            return None

        X       = df_dyn[DYNAMIC_FEATURES].values.astype(float)
        y       = df_dyn["fake"].values.astype(int)
        scaler  = MinMaxScaler()
        Xs      = scaler.fit_transform(X)
        models  = []
        np.random.seed(99)
        for i in range(2):
            idx    = np.random.choice(len(Xs), size=len(Xs), replace=True)
            Xb, yb = Xs[idx], y[idx]
            nb = GaussianNB(); nb.fit(Xb, yb)
            models.append((f"Dynamic-NaiveBayes-{i+1}", nb, scaler))
            dt = DecisionTreeClassifier(max_depth=8, min_samples_split=3,
                                        random_state=i * 13 + 5)
            dt.fit(Xb, yb)
            models.append((f"Dynamic-DecisionTree-{i+1}", dt, scaler))
        return models, len(df_dyn)

    # ── Image helpers ──────────────────────────────────────────────────────────
    @staticmethod
    def _load_image(path_or_url: str):
        if not IMAGE_SUPPORT or not path_or_url:
            return None, None
        try:
            if path_or_url.startswith("http"):
                with urllib.request.urlopen(path_or_url, timeout=10) as r:
                    raw = r.read()
            else:
                with open(path_or_url, "rb") as fh:
                    raw = fh.read()
            return Image.open(io.BytesIO(raw)).convert("RGB"), raw
        except Exception:
            return None, None

    def _image_similarity(self, input_phash: str | None) -> tuple[float, list]:
        if not IMAGE_SUPPORT or not input_phash:
            return 0.0, []
        stored = list(
            self.collection.find(
                {"profile_pic_phash": {"$exists": True, "$ne": None}},
                {"profile_pic_phash": 1, "username": 1, "_id": 0}
            ).sort("_id", -1).limit(50)
        )
        max_sim, match_usr = 0.0, None
        for doc in stored:
            try:
                h1  = imagehash.hex_to_hash(input_phash)
                h2  = imagehash.hex_to_hash(doc["profile_pic_phash"])
                sim = max(0.0, 1.0 - (h1 - h2) / (PHASH_SIZE ** 2))
            except Exception:
                sim = 0.0
            if sim > max_sim:
                max_sim, match_usr = sim, doc.get("username")
        reasons = []
        if max_sim >= 0.95:
            reasons.append({"rule": "Duplicate Image",
                            "detail": f"Matches '{match_usr}' (sim={max_sim:.2f})"})
        elif max_sim >= 0.75:
            reasons.append({"rule": "Similar Image",
                            "detail": f"Similar to '{match_usr}' (sim={max_sim:.2f})"})
        return max_sim, reasons

    # ── Ensemble ───────────────────────────────────────────────────────────────
    @staticmethod
    def _fake_prob(model, x: np.ndarray) -> float:
        proba   = model.predict_proba(x)[0]
        classes = list(model.classes_)
        return float(proba[classes.index(1)]) * 100.0 if 1 in classes else 0.0

    def _run_ensemble(self, static_vec, dynamic_vec, dynamic_models):
        scores = {}
        for label, model, scaler in self.static_models:
            scores[label] = round(self._fake_prob(model, scaler.transform(static_vec)), 2)
        if dynamic_models:
            for label, model, scaler in dynamic_models:
                scores[label] = round(self._fake_prob(model, scaler.transform(dynamic_vec)), 2)
        mean_risk = round(float(np.mean(list(scores.values()))), 4)
        return {
            "model_scores"    : scores,
            "risk_percentage" : mean_risk,
            "classification"  : "FAKE" if mean_risk > FAKE_THRESHOLD else "REAL",
            "models_used"     : len(scores),
        }

    # ── DB logging ─────────────────────────────────────────────────────────────
    def _log(self, username, profile_data, result, image_similarity,
             image_phash, extra_reasons, scanned_by,
             blockchain_hash="", blockchain_tx="") -> str:
        now         = datetime.datetime.utcnow()
        is_fake_int = 1 if result["classification"] == "FAKE" else 0
        reasons     = list(extra_reasons)
        if result["risk_percentage"] > FAKE_THRESHOLD and not reasons:
            reasons.append({
                "rule"  : "ML Ensemble",
                "detail": (f"Ensemble of {result['models_used']} models flagged "
                           f"with {result['risk_percentage']:.2f}% risk.")
            })
        record = {
            "profileId"  : str(uuid.uuid4()),
            "input"      : username,
            "username"   : username,
            "profileData": {
                "fullName"      : profile_data.get("fullName", ""),
                "biography"     : profile_data.get("biography", ""),
                "followersCount": profile_data.get("followersCount", 0),
                "followsCount"  : profile_data.get("followsCount", 0),
                "postsCount"    : profile_data.get("postsCount", 0),
                "verified"      : profile_data.get("verified", False),
                "profilePicUrl" : profile_data.get("profilePicUrl", ""),
                "isPrivate"     : profile_data.get("isPrivate", False),
                "externalUrl"   : profile_data.get("externalUrl", ""),
                "instagramId"   : profile_data.get("instagramId", ""),
            },
            "analysis"   : {
                "riskScore"      : int(round(result["risk_percentage"])),
                "fakeProbability": result["risk_percentage"],
                "verdict"        : result["classification"],
                "reasons"        : reasons,
            },
            "blockchainHash"        : blockchain_hash,
            "blockchainTx"          : blockchain_tx,
            "scannedBy"             : scanned_by,
            "fake"                  : is_fake_int,
            "model_scores"          : result["model_scores"],
            "models_used"           : result["models_used"],
            "image_similarity_score": image_similarity,
            "profile_pic_phash"     : image_phash,
            "createdAt"             : now,
            "updatedAt"             : now,
        }
        return str(self.collection.insert_one(record).inserted_id)

    # ── Public API ─────────────────────────────────────────────────────────────
    def predict(
        self,
        username       : str,
        profile_data   : dict,
        scanned_by     : str  = "api",
        blockchain_hash: str  = "",
        blockchain_tx  : str  = "",
    ) -> dict:
        """
        Run full pipeline. Returns result dict.
        """
        # Image
        pic_url   = (profile_data.get("profilePicUrl") or "")
        pil_img, raw_bytes = self._load_image(pic_url)
        image_phash  = None
        image_sha256 = None
        if pil_img and raw_bytes and IMAGE_SUPPORT:
            image_phash  = str(imagehash.phash(pil_img, hash_size=PHASH_SIZE))
            image_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        image_similarity, image_reasons = self._image_similarity(image_phash)

        # Feature vectors
        feats       = self.extract_features(username, profile_data)
        static_vec  = np.array([[feats[f] for f in STATIC_FEATURES]])
        dynamic_vec = np.array([[feats[f] for f in STATIC_FEATURES] + [image_similarity]])

        # Dynamic training
        dyn_result  = self._train_dynamic()
        dynamic_models, dyn_records = (dyn_result if dyn_result else (None, 0))

        # Ensemble
        result = self._run_ensemble(static_vec, dynamic_vec, dynamic_models)

        # Log
        doc_id = self._log(
            username, profile_data, result, image_similarity,
            image_phash, image_reasons, scanned_by,
            blockchain_hash, blockchain_tx
        )

        return {
            "username"      : username,
            "analysis"      : {
                "riskScore"      : int(round(result["risk_percentage"])),
                "fakeProbability": result["risk_percentage"],
                "verdict"        : result["classification"],
                "reasons"        : image_reasons,
            },
            "modelScores"   : result["model_scores"],
            "modelsUsed"    : result["models_used"],
            "dynamicRecords": dyn_records,
            "documentId"    : doc_id,
            "timestamp"     : datetime.datetime.utcnow().isoformat() + "Z",
        }

    def status(self) -> dict:
        try:
            self.client.server_info()
            db_ok = True
        except Exception:
            db_ok = False
        return {
            "mongoConnected" : db_ok,
            "staticModels"   : len(self.static_models),
            "trainCsvRows"   : len(pd.read_csv(TRAIN_CSV_PATH)),
        }
