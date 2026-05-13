"""
api.py  —  Flask REST API for Fake Profile Detection
Run locally : python api.py
Production  : gunicorn api:app
"""
import os
import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

from ml_engine import MLEngine

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

MONGO_URI       = os.environ.get(
    "MONGO_URI",
    "mongodb+srv://saravanaanandh2006:Saravana06@cluster0.4igv8lf.mongodb.net/"
    "authenticchaindb?appName=Cluster0"
)
DB_NAME         = os.environ.get("DB_NAME", "authenticchaindb")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "profiles")

# ── Initialise ML engine once at startup ───────────────────────────────────────
print("[API] Initialising ML engine...")
try:
    engine = MLEngine(MONGO_URI, DB_NAME, COLLECTION_NAME)
    print("[API] ML engine ready.")
except Exception as e:
    engine = None
    print(f"[API] WARNING: ML engine failed to initialise: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  ERROR HANDLERS
# ══════════════════════════════════════════════════════════════════════════════
@app.errorhandler(400)
def bad_request(e):
    return jsonify({"success": False, "error": str(e), "code": 400}), 400

@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Endpoint not found", "code": 404}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"success": False, "error": "Internal server error", "code": 500}), 500


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════════════════

# ── GET /health ───────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    """Simple liveness check for Render."""
    return jsonify({
        "success"  : True,
        "status"   : "ok",
        "service"  : "Fake Profile Detection API",
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
    }), 200


# ── GET /api/status ───────────────────────────────────────────────────────────
@app.route("/api/status", methods=["GET"])
def status():
    """Returns model and DB status."""
    if engine is None:
        return jsonify({"success": False, "error": "ML engine not initialised"}), 503
    info = engine.status()
    return jsonify({
        "success": True,
        "engine" : info,
    }), 200


# ── POST /api/predict ─────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.

    Request body (JSON):
    {
      "username"   : "aj_aakash3",
      "profileData": {
        "fullName"      : "Aakash",
        "biography"     : "dm for money",
        "followersCount": 54,
        "followsCount"  : 21,
        "postsCount"    : 0,
        "verified"      : false,
        "profilePicUrl" : "",
        "isPrivate"     : false,
        "externalUrl"   : "",
        "instagramId"   : "123456789"
      },
      "scannedBy"     : "my_app",       // optional
      "blockchainHash": "",             // optional
      "blockchainTx"  : ""              // optional
    }

    Response:
    {
      "success"      : true,
      "username"     : "aj_aakash3",
      "analysis"     : {
        "riskScore"      : 75,
        "fakeProbability": 75.42,
        "verdict"        : "FAKE",
        "reasons"        : []
      },
      "modelScores"  : { "Static-NaiveBayes-1": 100.0, ... },
      "modelsUsed"   : 8,
      "dynamicRecords": 24,
      "documentId"   : "6a04...",
      "timestamp"    : "2026-05-13T09:22:00Z"
    }
    """
    if engine is None:
        return jsonify({"success": False, "error": "ML engine not initialised"}), 503

    body = request.get_json(silent=True)
    if not body:
        return jsonify({
            "success": False,
            "error"  : "Request body must be JSON",
            "code"   : 400
        }), 400

    # ── Validate required fields ───────────────────────────────────────────────
    username = (body.get("username") or "").strip()
    if not username:
        return jsonify({
            "success": False,
            "error"  : "'username' is required",
            "code"   : 400
        }), 400

    profile_data = body.get("profileData")
    if not isinstance(profile_data, dict):
        return jsonify({
            "success": False,
            "error"  : "'profileData' object is required",
            "code"   : 400
        }), 400

    # ── Optional fields ────────────────────────────────────────────────────────
    scanned_by      = str(body.get("scannedBy", "api"))
    blockchain_hash = str(body.get("blockchainHash", ""))
    blockchain_tx   = str(body.get("blockchainTx", ""))

    # ── Run prediction ─────────────────────────────────────────────────────────
    try:
        result = engine.predict(
            username        = username,
            profile_data    = profile_data,
            scanned_by      = scanned_by,
            blockchain_hash = blockchain_hash,
            blockchain_tx   = blockchain_tx,
        )
        return jsonify({"success": True, **result}), 200

    except Exception as exc:
        return jsonify({
            "success": False,
            "error"  : str(exc),
            "code"   : 500
        }), 500


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
