"""
============================================================
  Fake Profile Detection System  —  Ensemble of 8 Models
  (4 Naive Bayes + 4 Decision Trees)

  MongoDB Schema (aligned with web-app):
  {
    input        : rawInput (username string),
    username     : profileData.username,
    profileData  : {
        fullName       : str,
        biography      : str,
        followersCount : int,
        followsCount   : int,
        postsCount     : int,
        verified       : bool,
        profilePicUrl  : str,
        isPrivate      : bool,
        externalUrl    : str,
        instagramId    : str,
    },
    analysis     : {
        riskScore       : 0-100,
        fakeProbability : 0.0-100.0,
        verdict         : "FAKE" | "REAL",
        reasons         : [ {rule, detail}, ... ],
    },
    blockchainHash : str,
    blockchainTx   : str,
    scannedBy      : str,
    fake           : 0 | 1,           # mirrors verdict — used for ML training
    model_scores   : { model: score },
    models_used    : int,
    createdAt      : datetime,
    updatedAt      : datetime,
  }

  ML FEATURES derived from profileData:
    has_profile_pic, username_len, username_has_number,
    full_name_len, is_private, bio_len, has_external_url,
    posts_count, followers_count, following_count
  DYNAMIC (+ image):
    image_similarity_score
============================================================
"""

import os
import sys
import io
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

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding="utf-8")

# ── Optional image support ─────────────────────────────────────────────────────
try:
    from PIL import Image
    import imagehash
    IMAGE_SUPPORT = True
except ImportError:
    IMAGE_SUPPORT = False
    warnings.warn(
        "'Pillow' or 'imagehash' not installed. "
        "Image similarity will be 0.0. "
        "Run:  pip install Pillow imagehash"
    )

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
MONGO_URI = (
    "mongodb+srv://saravanaanandh2006:Saravana06@cluster0.4igv8lf.mongodb.net/"
    "authenticchaindb?appName=Cluster0"
)
DB_NAME         = "authenticchaindb"
COLLECTION_NAME = "profiles"
TRAIN_CSV_PATH  = "train.csv"
SCANNED_BY      = "ml_ensemble"

# Features for STATIC models (train.csv — no image column)
STATIC_FEATURES = [
    "has_profile_pic",
    "username_len",
    "username_has_number",
    "full_name_len",
    "is_private",
    "bio_len",
    "has_external_url",
    "posts_count",
    "followers_count",
    "following_count",
]

# Features for DYNAMIC models (MongoDB — includes image similarity)
DYNAMIC_FEATURES = STATIC_FEATURES + ["image_similarity_score"]

FAKE_THRESHOLD      = 50.0
MIN_DYNAMIC_RECORDS = 0
PHASH_SIZE          = 8


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  MONGODB — CONNECTION
# ═══════════════════════════════════════════════════════════════════════════════
def connect_mongodb():
    """Return (client, collection) for the profiles collection."""
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=8000)
        client.server_info()
        col = client[DB_NAME][COLLECTION_NAME]
        print("Connected to MongoDB Atlas successfully.")
        return client, col
    except Exception as exc:
        print(f"MongoDB Connection Error: {exc}")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  IMAGE ANALYSIS — HASHING & SIMILARITY
# ═══════════════════════════════════════════════════════════════════════════════
def load_image(path_or_url: str):
    if not IMAGE_SUPPORT:
        return None, None
    try:
        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            with urllib.request.urlopen(path_or_url, timeout=15) as resp:
                raw = resp.read()
        else:
            with open(path_or_url, "rb") as fh:
                raw = fh.read()
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        return pil_img, raw
    except Exception as exc:
        print(f"  WARNING: Could not load image from '{path_or_url}': {exc}")
        return None, None


def compute_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_phash_str(pil_image) -> str | None:
    if not IMAGE_SUPPORT or pil_image is None:
        return None
    try:
        return str(imagehash.phash(pil_image, hash_size=PHASH_SIZE))
    except Exception:
        return None


def phash_similarity(phash_a: str, phash_b: str) -> float:
    if not phash_a or not phash_b:
        return 0.0
    try:
        h1 = imagehash.hex_to_hash(phash_a)
        h2 = imagehash.hex_to_hash(phash_b)
        max_bits = PHASH_SIZE * PHASH_SIZE
        return max(0.0, 1.0 - (h1 - h2) / max_bits)
    except Exception:
        return 0.0


def analyze_image_similarity(input_phash: str | None, collection, top_n: int = 50):
    if not IMAGE_SUPPORT or not input_phash:
        return 0.0, []

    stored = list(
        collection.find(
            {"profile_pic_phash": {"$exists": True, "$ne": None}},
            {"profile_pic_phash": 1, "username": 1, "_id": 0}
        ).sort("_id", -1).limit(top_n)
    )

    if not stored:
        print("  INFO: No stored pHash values in DB yet. Similarity = 0.0")
        return 0.0, []

    max_sim   = 0.0
    match_usr = None
    for doc in stored:
        sim = phash_similarity(input_phash, doc.get("profile_pic_phash"))
        if sim > max_sim:
            max_sim   = sim
            match_usr = doc.get("username", "unknown")

    print(f"  Image pHash similarity (max vs DB): {max_sim:.4f}")

    reasons = []
    if max_sim >= 0.95:
        reasons.append({
            "rule"  : "Duplicate Image",
            "detail": f"Profile image matches existing profile ('{match_usr}', similarity={max_sim:.2f})"
        })
    elif max_sim >= 0.75:
        reasons.append({
            "rule"  : "Similar Image",
            "detail": f"Profile image is highly similar to '{match_usr}' (similarity={max_sim:.2f})"
        })

    return max_sim, reasons


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  FEATURE EXTRACTION — from profileData dict
# ═══════════════════════════════════════════════════════════════════════════════
def extract_features(username: str, profile_data: dict) -> dict:
    """
    Derive the 10 ML features from the profileData schema.
    profileData keys: fullName, biography, followersCount, followsCount,
                      postsCount, verified, profilePicUrl, isPrivate,
                      externalUrl, instagramId
    """
    pic_url  = profile_data.get("profilePicUrl", "") or ""
    bio      = profile_data.get("biography", "")     or ""
    ext_url  = profile_data.get("externalUrl", "")   or ""
    fullname = profile_data.get("fullName", "")       or ""

    return {
        "has_profile_pic"    : 1 if pic_url.strip() else 0,
        "username_len"       : len(username),
        "username_has_number": int(any(c.isdigit() for c in username)),
        "full_name_len"      : len(fullname),
        "is_private"         : int(bool(profile_data.get("isPrivate", False))),
        "bio_len"            : len(bio),
        "has_external_url"   : 1 if ext_url.strip() else 0,
        "posts_count"        : int(profile_data.get("postsCount", 0)     or 0),
        "followers_count"    : int(profile_data.get("followersCount", 0) or 0),
        "following_count"    : int(profile_data.get("followsCount", 0)   or 0),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  STATIC MODEL TRAINING  —  train.csv
# ═══════════════════════════════════════════════════════════════════════════════
def train_static_models(csv_path: str = TRAIN_CSV_PATH) -> list:
    """Train 2 GaussianNB + 2 DecisionTree models on train.csv."""
    df = pd.read_csv(csv_path)
    missing = [c for c in STATIC_FEATURES + ["fake"] if c not in df.columns]
    if missing:
        raise ValueError(f"train.csv missing columns: {missing}")

    X = df[STATIC_FEATURES].values.astype(float)
    y = df["fake"].values.astype(int)

    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    models = []
    np.random.seed(42)
    for i in range(2):
        idx      = np.random.choice(len(X_scaled), size=int(len(X_scaled) * 0.85), replace=True)
        Xb, yb  = X_scaled[idx], y[idx]

        nb = GaussianNB()
        nb.fit(Xb, yb)
        models.append((f"Static-NaiveBayes-{i+1}", nb, scaler))

        dt = DecisionTreeClassifier(max_depth=6, min_samples_split=4, random_state=i * 7)
        dt.fit(Xb, yb)
        models.append((f"Static-DecisionTree-{i+1}", dt, scaler))

    print(f"Static models trained on {len(df)} rows from '{csv_path}'.")
    return models


# ═══════════════════════════════════════════════════════════════════════════════
#  5.  DYNAMIC MODEL TRAINING  —  MongoDB (new schema)
# ═══════════════════════════════════════════════════════════════════════════════
def train_dynamic_models(collection) -> list | None:
    """
    Fetch records from MongoDB that have a 'fake' label (stored by this system).
    Derive DYNAMIC_FEATURES from the nested profileData fields.
    Train 2 GaussianNB + 2 DecisionTree models.
    """
    # Fetch all records that have profileData and a fake label
    data = list(
        collection.find(
            {"fake": {"$exists": True}, "profileData": {"$exists": True}},
            {
                "username"              : 1,
                "profileData"           : 1,
                "fake"                  : 1,
                "image_similarity_score": 1,
                "_id"                   : 0,
            }
        ).sort("_id", -1)
    )

    if len(data) == 0:
        print("  INFO: No new-schema records in MongoDB yet. Skipping dynamic training.")
        return None

    # ── Build flat feature DataFrame ──────────────────────────────────────────
    rows = []
    for doc in data:
        pd_sub   = doc.get("profileData", {}) or {}
        username = doc.get("username", "")
        feats    = extract_features(username, pd_sub)
        feats["image_similarity_score"] = float(
            doc.get("image_similarity_score", 0.0) or 0.0
        )
        feats["fake"] = int(doc.get("fake", 0))
        rows.append(feats)

    if not rows:
        print("  INFO: No usable rows extracted from MongoDB. Skipping dynamic training.")
        return None

    df_dyn = pd.DataFrame(rows)

    # Only call dropna on columns that actually exist in the DataFrame
    existing_subset = [c for c in DYNAMIC_FEATURES + ["fake"] if c in df_dyn.columns]
    missing_cols    = [c for c in DYNAMIC_FEATURES + ["fake"] if c not in df_dyn.columns]
    if missing_cols:
        print(f"  WARNING: Missing expected columns: {missing_cols}. They will default to 0.")
        for col in missing_cols:
            df_dyn[col] = 0

    df_dyn = df_dyn.dropna(subset=DYNAMIC_FEATURES + ["fake"])

    # ── Print training data BEFORE training ───────────────────────────────────
    print("\n" + "=" * 72)
    print("  DYNAMIC TRAINING DATA  —  fetched from MongoDB")
    print("=" * 72)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 130)
    pd.set_option("display.float_format", "{:.4f}".format)
    display_cols = [c for c in DYNAMIC_FEATURES + ["fake"] if c in df_dyn.columns]
    print(df_dyn[display_cols].to_string(index=True))
    n_fake = int(df_dyn["fake"].sum())
    n_real = len(df_dyn) - n_fake
    print(f"\n  Total records : {len(df_dyn)}  |  Fake: {n_fake}  |  Real: {n_real}")
    print("=" * 72 + "\n")

    if len(df_dyn) < MIN_DYNAMIC_RECORDS:
        print(f"  WARNING: After cleaning, only {len(df_dyn)} usable dynamic records.")
        return None

    X = df_dyn[DYNAMIC_FEATURES].values.astype(float)
    y = df_dyn["fake"].values.astype(int)

    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    models = []
    np.random.seed(99)
    for i in range(2):
        idx     = np.random.choice(len(X_scaled), size=len(X_scaled), replace=True)
        Xb, yb = X_scaled[idx], y[idx]

        nb = GaussianNB()
        nb.fit(Xb, yb)
        models.append((f"Dynamic-NaiveBayes-{i+1}", nb, scaler))

        dt = DecisionTreeClassifier(max_depth=8, min_samples_split=3, random_state=i * 13 + 5)
        dt.fit(Xb, yb)
        models.append((f"Dynamic-DecisionTree-{i+1}", dt, scaler))

    print(f"Dynamic models trained on {len(df_dyn)} MongoDB records.")
    return models


# ═══════════════════════════════════════════════════════════════════════════════
#  6.  PREDICTION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
def run_ensemble(
    static_models : list,
    dynamic_models: list | None,
    static_vec    : np.ndarray,
    dynamic_vec   : np.ndarray,
) -> dict:
    def fake_prob(model, x: np.ndarray) -> float:
        """
        Return probability of class 1 (FAKE) safely.
        If the model was trained on only one class (e.g. all REAL),
        predict_proba returns a single column and [0][1] would crash.
        """
        proba   = model.predict_proba(x)[0]
        classes = list(model.classes_)
        if 1 in classes:
            return float(proba[classes.index(1)]) * 100.0
        return 0.0  # model never saw class 1 → definitely not FAKE

    scores = {}

    for (label, model, scaler) in static_models:
        x = scaler.transform(static_vec)
        scores[label] = round(fake_prob(model, x), 2)

    if dynamic_models:
        for (label, model, scaler) in dynamic_models:
            x = scaler.transform(dynamic_vec)
            scores[label] = round(fake_prob(model, x), 2)

    all_scores     = list(scores.values())
    mean_risk      = round(float(np.mean(all_scores)), 4)
    classification = "FAKE" if mean_risk > FAKE_THRESHOLD else "REAL"

    return {
        "model_scores"    : scores,
        "risk_percentage" : mean_risk,
        "classification"  : classification,
        "models_used"     : len(all_scores),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  7.  DATA LOGGING — NEW SCHEMA
# ═══════════════════════════════════════════════════════════════════════════════
def log_to_mongodb(
    collection      ,
    raw_input       : str,
    username        : str,
    profile_data    : dict,
    image_similarity: float,
    image_phash     : str | None,
    result          : dict,
    extra_reasons   : list,
    blockchain_hash : str = "",
    blockchain_tx   : str = "",
) -> str:
    """
    Insert one prediction record using the new schema:
    {
      input, username, profileData, analysis,
      blockchainHash, blockchainTx, scannedBy,
      fake, model_scores, models_used, createdAt, updatedAt
    }
    """
    now         = datetime.datetime.utcnow()
    is_fake_int = 1 if result["classification"] == "FAKE" else 0

    # Build reasons — add ML flag if high risk and no other reason
    reasons = list(extra_reasons)
    if result["risk_percentage"] > FAKE_THRESHOLD and not reasons:
        reasons.append({
            "rule"  : "ML Ensemble",
            "detail": (
                f"Ensemble of {result['models_used']} models flagged this profile "
                f"with {result['risk_percentage']:.2f}% risk."
            )
        })

    record = {
        # ── Unique ID required by collection index ──────────────────────────
        "profileId": str(uuid.uuid4()),

        # ── Web-app aligned top-level fields ───────────────────────────────
        "input"    : raw_input,
        "username" : username,

        # ── Nested profileData ─────────────────────────────────────────────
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

        # ── Nested analysis ────────────────────────────────────────────────
        "analysis": {
            "riskScore"      : int(round(result["risk_percentage"])),
            "fakeProbability": result["risk_percentage"],
            "verdict"        : result["classification"],
            "reasons"        : reasons,
        },

        # ── Blockchain placeholders ────────────────────────────────────────
        "blockchainHash": blockchain_hash,
        "blockchainTx"  : blockchain_tx,

        # ── Meta ───────────────────────────────────────────────────────────
        "scannedBy"  : SCANNED_BY,

        # ── ML fields (for dynamic re-training) ───────────────────────────
        "fake"                  : is_fake_int,
        "model_scores"          : result["model_scores"],
        "models_used"           : result["models_used"],
        "image_similarity_score": image_similarity,
        "profile_pic_phash"     : image_phash,
        "createdAt"             : now,
        "updatedAt"             : now,
    }

    inserted = collection.insert_one(record)
    return str(inserted.inserted_id)


# ═══════════════════════════════════════════════════════════════════════════════
#  8.  INPUT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def prompt_int(label: str, default: int = 0) -> int:
    raw = input(f"  {label} [{default}]: ").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def prompt_binary(label: str, default: int = 0) -> int:
    while True:
        raw = input(f"  {label} (0/1) [{default}]: ").strip()
        if raw == "":
            return default
        if raw in ("0", "1"):
            return int(raw)
        print("    Please enter 0 or 1.")


def collect_profile_data(username: str) -> dict:
    """
    Prompt user for all profileData fields.
    Auto-derives: username_len, username_has_number.
    """
    print(f"\n  [Auto] username_len        = {len(username)}")
    print(f"  [Auto] username_has_number = {int(any(c.isdigit() for c in username))}")
    print("  Fill in the remaining profileData fields:\n")

    full_name  = input("  Full name (press Enter to skip): ").strip()
    biography  = input("  Bio text  (press Enter to skip): ").strip()
    pic_url    = input("  Profile picture URL or local path (Enter to skip): ").strip()
    ext_url    = input("  External URL in bio (Enter to skip): ").strip()
    insta_id   = input("  Instagram numeric ID (Enter to skip): ").strip()

    followers  = prompt_int("Followers count", 0)
    follows    = prompt_int("Following count", 0)
    posts      = prompt_int("Posts count", 0)
    is_private = prompt_binary("Is account private?", 0)
    verified   = prompt_binary("Is account verified?", 0)

    return {
        "fullName"      : full_name,
        "biography"     : biography,
        "followersCount": followers,
        "followsCount"  : follows,
        "postsCount"    : posts,
        "verified"      : bool(verified),
        "profilePicUrl" : pic_url,
        "isPrivate"     : bool(is_private),
        "externalUrl"   : ext_url,
        "instagramId"   : insta_id,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  9.  DISPLAY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def print_results(result: dict, username: str, doc_id: str) -> None:
    w = 60
    print("\n" + "=" * w)
    print("  PREDICTION RESULTS")
    print("=" * w)
    print(f"  Username   : @{username}")
    print(f"  Models used: {result['models_used']}")
    print(f"\n  Per-Model Risk Scores:")
    print("  " + "-" * (w - 2))
    for name, score in result["model_scores"].items():
        bar = "#" * int(score / 5) + "-" * (20 - int(score / 5))
        print(f"  {name:<32} [{bar}] {score:6.2f}%")
    print("  " + "-" * (w - 2))
    print(f"\n  Final Risk Score      : {result['risk_percentage']:.4f}%")
    label = "*** FAKE PROFILE ***" if result["classification"] == "FAKE" else "--- REAL PROFILE ---"
    print(f"  Final Verdict         : {label}")
    print(f"\n  MongoDB Document ID   : {doc_id}")
    print("=" * w)


# ═══════════════════════════════════════════════════════════════════════════════
#  10. MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Fake Profile Detection System  |  8-Model Ensemble")
    print("  4 Naive Bayes + 4 Decision Trees")
    print("=" * 60)

    # ── Connect ───────────────────────────────────────────────────────────────
    client, collection = connect_mongodb()

    # ── Train static models from train.csv ────────────────────────────────────
    if not os.path.exists(TRAIN_CSV_PATH):
        print(f"ERROR: '{TRAIN_CSV_PATH}' not found.")
        sys.exit(1)
    static_models = train_static_models(TRAIN_CSV_PATH)

    print("\nSystem ready. Type 'q' at any prompt to quit.\n")

    while True:
        print("\n" + "─" * 60)
        print("  NEW PROFILE ANALYSIS")
        print("─" * 60)

        # ── Username ───────────────────────────────────────────────────────
        raw_input = input("  Instagram Username (without @): ").strip()
        if raw_input.lower() in ("q", "quit", "exit"):
            break
        username = raw_input or "unknown_user"

        # ── Collect profileData ────────────────────────────────────────────
        profile_data = collect_profile_data(username)

        # ── Image analysis ─────────────────────────────────────────────────
        print("\n  -- Profile Picture Analysis --")
        pic_path = profile_data.get("profilePicUrl", "").strip()
        if not pic_path:
            pic_path = input(
                "  Local path or URL to profile picture (Enter to skip): "
            ).strip()
        if pic_path.lower() in ("q", "quit"):
            break

        image_phash = None
        if pic_path:
            pil_image, raw_bytes = load_image(pic_path)
            if pil_image is not None and raw_bytes is not None:
                image_phash = compute_phash_str(pil_image)
                print(f"  Image SHA-256 : {compute_sha256(raw_bytes)[:20]}...")
                print(f"  Image pHash   : {image_phash}")
            else:
                print("  Image could not be loaded. Skipping image analysis.")

        image_similarity, image_reasons = analyze_image_similarity(
            image_phash, collection
        )

        # ── Dynamic model training from MongoDB ────────────────────────────
        print("\n  Fetching latest data from MongoDB for dynamic training...")
        dynamic_models = train_dynamic_models(collection)

        # ── Feature vectors ────────────────────────────────────────────────
        attrs       = extract_features(username, profile_data)
        static_vec  = np.array([[attrs[f] for f in STATIC_FEATURES]])
        dynamic_vec = np.array(
            [[attrs[f] for f in STATIC_FEATURES] + [image_similarity]]
        )

        # ── Ensemble prediction ────────────────────────────────────────────
        result = run_ensemble(static_models, dynamic_models, static_vec, dynamic_vec)

        # ── Log to MongoDB (new schema) ────────────────────────────────────
        doc_id = log_to_mongodb(
            collection       = collection,
            raw_input        = username,
            username         = username,
            profile_data     = profile_data,
            image_similarity = image_similarity,
            image_phash      = image_phash,
            result           = result,
            extra_reasons    = image_reasons,
            blockchain_hash  = "",
            blockchain_tx    = "",
        )

        print_results(result, username, doc_id)
        print("  Result logged to MongoDB Atlas.")

        again = input("\n  Analyse another profile? (y/n) [y]: ").strip().lower()
        if again in ("n", "no", "q"):
            break

    client.close()
    print("\nAll done. Goodbye!")


if __name__ == "__main__":
    main()