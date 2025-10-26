# posture_server_debug.py
import os, cv2, mediapipe as mp, numpy as np, math, time, json, threading
from collections import deque
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

# ============== Optional: Google Gemini (AI messaging) ==============
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = None
if API_KEY:
    try:
        import google.generativeai as genai
        from google.generativeai.types import GenerationConfig
        genai.configure(api_key=API_KEY)
        GEMINI_MODEL = genai.GenerativeModel("models/gemma-3-12b-it")
    except Exception as e:
        print(f"[AI] Failed to init Gemini SDK: {e}")
        GEMINI_MODEL = None

print(f"[AI] GEMINI_API_KEY present: {bool(API_KEY)}")
print(f"[AI] Gemini enabled: {GEMINI_MODEL is not None}")

# ============== HTTP server (/latest) ==============
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# Minimal payload for frontend
latest_min = {"status": "NO_DATA", "message": "Waiting for data", "persist_seconds": 0.0}
# Full payload for debugging
latest_dbg = {"state": "NO_DATA", "calibrating": True}

@app.get("/latest")
def get_latest_min():
    return JSONResponse(latest_min)

@app.get("/latest_debug")
def get_latest_debug():
    return JSONResponse(latest_dbg)

# Simple endpoint to sanity-check Gemini
@app.get("/ai_test")
def ai_test():
    summary = {
        "trigger": "TEST",
        "now_state": "BAD",
        "persist_s": 5.0,
        "direction": "right",
        "zscores": {"head_forward": 1.0, "neck_flex": 0.9, "torso_forward": 1.2, "chin_to_chest": 1.1, "side_tilt": 1.6}
    }
    return {"using_ai": GEMINI_MODEL is not None, "msg": generate_feedback_with_gemini(summary)}

def start_api_server():
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

# ============== Sensitivity / thresholds (binary) ==============
EMA_ALPHA = 0.3
BAD_CUT   = 0.60         # ↓ lower so realistic slouch crosses BAD
SIDE_TILT_CUT = 1.20     # count strong side tilt as BAD too
EPS = 1e-6

# ============== Pose setup (frames come from /ingest_frame) ==============
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# ============== helpers ==============
def to_xy(lm, w, h): return np.array([lm.x * w, lm.y * h], dtype=np.float32)
def mid(p1, p2): return (p1 + p2) * 0.5
def dist(a, b): return float(np.linalg.norm(a - b))
def deg_from_vertical(base, top):
    v = top - base; dx = float(v[0]); dy = float(v[1])
    return math.degrees(math.atan2(abs(dx), abs(dy) + EPS))
def line_deg(p_left, p_right):
    return math.degrees(math.atan2(float(p_right[1] - p_left[1]), float(p_right[0] - p_left[0])))
def lateral_shift(sho_mid, hip_mid, torso_len):
    return abs(float(sho_mid[0] - hip_mid[0])) / max(torso_len, EPS)
def safe_std(x):
    if len(x) < 2: return 1.0
    s = float(np.std(x))
    return s if s > 1e-6 else 1.0
def ema(prev, x, alpha=EMA_ALPHA): return x if prev is None else alpha * x + (1 - alpha) * prev
def z_pos(x, mu, sigma): return max(0.0, (x - mu) / max(sigma, 1.0))
def z_neg(x, mu, sigma): return max(0.0, (mu - x) / max(sigma, 1.0))
def avg_visibility(lms, ids):
    vals = [lms[i].visibility for i in ids]
    return float(np.mean(vals)) if vals else 0.0
def point_line_distance(p, a, b):
    ap = p - a; ab = b - a
    denom = np.linalg.norm(ab) + EPS
    proj = ab * (np.dot(ap, ab) / (denom**2))
    ortho = ap - proj
    return float(np.linalg.norm(ortho))
def direction_from_sign(val: float) -> str:
    if val > 0.04: return "right"
    if val < -0.04: return "left"
    return ""

# ============== calibration/state ==============
calib_seconds = 10.0
calib_start_time = time.time()
calib_done = False

calib = {
    "delta": [], "head_fwd": [], "torso_deg": [], "neck_deg": [],
    "shoulder_ratio": [], "ear_over_hip": [], "interseg_deg": [],
    "shoulder_line_deg": [], "hip_line_deg": [], "lat_shift": [],
    "chin_chest": [],
}
base = {}
slouch_score_ema = None
current_state = "CALIBRATING"
prev_state = current_state
state_change_time = time.time()

# ============== rule tip (short; AI will describe) ==============
def make_tip_binary(state: str) -> str:
    if state == "BAD":
        return "Sit taller: lift sternum, stack shoulders, chin slightly back."
    if state == "CALIBRATING":
        return "Calibrating upright baseline. Sit naturally upright."
    if state == "NO_POSE":
        return "Move into view and face the camera."
    return "Nice posture. Keep chin level and shoulders relaxed."

# ============== AI summary + call helpers ==============
def build_summary(trigger: str, out: dict, mu: dict, sd: dict, side_score_ema: float):
    try:
        direction = direction_from_sign((out["_sho_x"] - out["_hip_x"]) / max(out["_torso_len_px"], 1e-6))
    except Exception:
        direction = ""
    zscores = {
        "head_forward": round(z_pos(out["head_fwd"], mu.get("head_fwd", 0), sd.get("head_fwd", 1)), 2),
        "neck_flex":   round(z_pos(out["neck_deg"], mu.get("neck_deg", 0), sd.get("neck_deg", 1)), 2),
        "torso_forward": round(z_pos(out["torso_deg"], mu.get("torso_deg", 0), sd.get("torso_deg", 1)), 2),
        "chin_to_chest": round(z_neg(out["chin_chest"], mu.get("chin_chest", 0), sd.get("chin_chest", 1)), 2),
        "side_tilt":   round(side_score_ema or 0.0, 2),
    }
    return {
        "trigger": trigger,
        "now_state": out["state"],
        "persist_s": out["persist_seconds"],
        "direction": direction,
        "zscores": zscores
    }

def generate_feedback_with_gemini(summary: dict) -> str | None:
    if GEMINI_MODEL is None:
        return None
    prompt = (
        "Provide one brief, neutral posture description (<=120 chars). "
        "No advice. "
        f"Context: {json.dumps(summary, ensure_ascii=False)}"
    )
    def _first_text(resp):
        for cand in getattr(resp, "candidates", []) or []:
            content = getattr(cand, "content", None)
            for part in (getattr(content, "parts", []) or []):
                t = getattr(part, "text", None)
                if t and t.strip():
                    return " ".join(t.strip().split())[:160]
        return None
    try:
        from google.generativeai.types import GenerationConfig
        cfg = GenerationConfig(temperature=0.3, top_p=0.9, top_k=40, max_output_tokens=128,
                               response_mime_type="text/plain", candidate_count=1)
        resp = GEMINI_MODEL.generate_content(prompt, generation_config=cfg)
        txt = _first_text(resp)
        if txt: return txt
        resp2 = GEMINI_MODEL.generate_content(
            f"One concise observation: {json.dumps(summary, ensure_ascii=False)}",
            generation_config=GenerationConfig(temperature=0.2, max_output_tokens=128,
                                              response_mime_type="text/plain", candidate_count=1),
        )
        return _first_text(resp2)
    except Exception as e:
        print(f"[AI] Gemini error (handled): {e}")
        return None

def maybe_ai_message(trigger: str | None, out: dict, mu: dict, sd: dict,
                     side_score_ema: float, fallback_tip: str) -> str:
    ai_text = None
    try:
        summary = build_summary(trigger or "POLL", out, mu, sd, side_score_ema)
        ai_text = generate_feedback_with_gemini(summary)
    except Exception as e:
        print(f"[AI] summary/gen error: {e}")
    return ai_text.strip() if ai_text else fallback_tip

# ============== Classic scorer but BINARY state ==============
def slouch_score_binary(
    neck_deg, torso_deg, delta_deg, head_fwd, shoulder_ratio,
    interseg_deg, shoulder_line_deg, hip_line_deg, lat_shift, chin_chest,
    mu, sd, prev_ema
):
    # slouching (dominant)
    s_delta = z_neg(delta_deg,   mu["delta"],        sd["delta"])
    s_torso = z_pos(torso_deg,   mu["torso_deg"],    sd["torso_deg"])
    s_neck  = z_pos(neck_deg,    mu["neck_deg"],     sd["neck_deg"])
    s_head  = z_pos(head_fwd,    mu["head_fwd"],     sd["head_fwd"])
    s_shrat = z_neg(shoulder_ratio, mu["shoulder_ratio"], sd["shoulder_ratio"])
    s_inter = z_neg(interseg_deg, mu["interseg_deg"], sd["interseg_deg"]) * 0.1
    s_chin  = z_neg(chin_chest,  mu["chin_chest"],   sd["chin_chest"])

    slouch = 0.30*s_delta + 0.25*s_torso + 0.20*s_neck + 0.10*s_head + 0.10*s_shrat + 0.05*s_inter + 0.20*s_chin
    slouch_ema = ema(prev_ema, slouch, EMA_ALPHA)

    # side tilt score (used for BAD too)
    z_sh_line = abs(shoulder_line_deg - mu["shoulder_line_deg"]) / max(sd["shoulder_line_deg"], 1.0)
    z_hip_line = abs(hip_line_deg      - mu["hip_line_deg"])      / max(sd["hip_line_deg"],      1.0)
    z_lat      = z_pos(lat_shift, mu["lat_shift"], sd["lat_shift"])
    side_tilt_score = 0.6*z_sh_line + 0.4*z_hip_line + 0.5*z_lat

    # === Binary state: BAD if slouch high OR side tilt high ===
    side_bad = side_tilt_score >= SIDE_TILT_CUT
    bad_by_slouch = (slouch_ema is not None and slouch_ema >= BAD_CUT)
    state = "BAD" if (bad_by_slouch or side_bad) else "GOOD"

    # Debug print to verify thresholds at runtime
    try:
        print(f"[SCORE] slouch_ema={slouch_ema:.3f} (cut {BAD_CUT}) | side={side_tilt_score:.2f} (cut {SIDE_TILT_CUT}) -> {state}")
    except Exception:
        pass

    return slouch, slouch_ema, side_tilt_score, state

# ============== Frame path used by frontend (NO camera here) ==============
def process_frame_from_array(img_bgr: np.ndarray):
    """
    Runs one inference step on a BGR image coming from the frontend.
    Updates latest_min and latest_dbg and returns a compact result.
    """
    global calib_done, base, slouch_score_ema
    global current_state, prev_state, state_change_time
    global latest_dbg, latest_min

    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    tick_time = time.time()

    # ===== No pose =====
    if not results.pose_landmarks:
        payload = {
            "neck_deg": None, "torso_deg": None, "delta_deg": None,
            "state": "NO_POSE",
            "persist_seconds": round(tick_time - state_change_time, 2),
            "visibility_ok": False,
            "calibrating": not calib_done,
            "slouch_score_ema": None,
            "chin_chest": None
        }
        msg_text = make_tip_binary("NO_POSE")
        latest_dbg = payload | {"ai_message": msg_text}
        latest_min = {"status": payload["state"], "message": msg_text, "persist_seconds": payload["persist_seconds"]}
        return {"status": payload["state"], "message": msg_text, "persist_seconds": payload["persist_seconds"]}

    # ===== Landmarks / features =====
    lms = results.pose_landmarks.landmark
    L_SH = to_xy(lms[mp_pose.PoseLandmark.LEFT_SHOULDER.value], w, h)
    R_SH = to_xy(lms[mp_pose.PoseLandmark.RIGHT_SHOULDER.value], w, h)
    L_HP = to_xy(lms[mp_pose.PoseLandmark.LEFT_HIP.value], w, h)
    R_HP = to_xy(lms[mp_pose.PoseLandmark.RIGHT_HIP.value], w, h)
    L_ER = to_xy(lms[mp_pose.PoseLandmark.LEFT_EAR.value], w, h)
    R_ER = to_xy(lms[mp_pose.PoseLandmark.RIGHT_EAR.value], w, h)
    NOSE = to_xy(lms[mp_pose.PoseLandmark.NOSE.value], w, h)

    SHO = mid(L_SH, R_SH); HIP = mid(L_HP, R_HP); EAR = mid(L_ER, R_ER)
    torso_len = dist(HIP, SHO) + EPS

    vis_ok = avg_visibility(lms, [
        mp_pose.PoseLandmark.LEFT_SHOULDER.value,
        mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
        mp_pose.PoseLandmark.LEFT_HIP.value,
        mp_pose.PoseLandmark.RIGHT_HIP.value,
        mp_pose.PoseLandmark.LEFT_EAR.value,
        mp_pose.PoseLandmark.RIGHT_EAR.value,
    ]) >= 0.6

    neck_deg = round(deg_from_vertical(SHO, EAR), 2)
    torso_deg = round(deg_from_vertical(HIP, SHO), 2)
    delta_deg = round(abs(neck_deg - torso_deg), 2)
    head_fwd = round(abs(float(EAR[0] - SHO[0])) / max(torso_len, EPS), 3)
    ear_over_hip = round(abs(float(EAR[0] - HIP[0])) / max(torso_len, EPS), 3)
    shoulder_ratio = round(dist(L_SH, R_SH) / max(torso_len, EPS), 3)
    v1 = SHO - HIP; v2 = EAR - SHO
    c = float(np.dot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2) + EPS)
    c = min(1.0, max(-1.0, c))
    interseg_deg = round(math.degrees(math.acos(c)), 2)
    shoulder_line_deg = round(line_deg(L_SH, R_SH), 2)
    hip_line_deg = round(line_deg(L_HP, R_HP), 2)
    lat_shift = round(lateral_shift(SHO, HIP, torso_len), 3)

    # chin-to-chest proxy
    nose_to_shoulder_px = point_line_distance(NOSE, L_SH, R_SH)
    chin_chest = round(nose_to_shoulder_px / max(torso_len, EPS), 3)

    # ===== Calibration collect =====
    if not calib_done and vis_ok:
        for k, v in {
            "delta": delta_deg, "head_fwd": head_fwd, "torso_deg": torso_deg, "neck_deg": neck_deg,
            "shoulder_ratio": shoulder_ratio, "ear_over_hip": ear_over_hip, "interseg_deg": interseg_deg,
            "shoulder_line_deg": shoulder_line_deg, "hip_line_deg": hip_line_deg, "lat_shift": lat_shift,
            "chin_chest": chin_chest,
        }.items():
            calib[k].append(v)

    # ===== Finish calibration =====
    if not calib_done and (time.time() - calib_start_time) >= calib_seconds:
        base.update({k: {"mu": float(np.mean(v)) if len(v) > 0 else 0.0,
                         "sd": safe_std(v) if len(v) > 1 else 1.0}
                     for k, v in calib.items()})
        calib_done = True
        prev_state = current_state
        current_state = "GOOD"
        state_change_time = time.time()
        print("[CALIB] Baseline saved.")

    # ===== During calibration =====
    if not calib_done:
        seconds_left = round(max(0.0, calib_seconds - (time.time() - calib_start_time)), 1)
        payload = {
            "neck_deg": neck_deg, "torso_deg": torso_deg, "delta_deg": delta_deg,
            "chin_chest": chin_chest, "state": "CALIBRATING", "seconds_left": seconds_left,
            "visibility_ok": bool(vis_ok), "calibrating": True, "slouch_score_ema": None
        }
        msg_text = make_tip_binary("CALIBRATING")
        latest_dbg = payload | {"ai_message": msg_text}
        latest_min = {"status": "CALIBRATING", "message": "Sit your best for 10 seconds", "persist_seconds": 0.0}
        return {"status": "CALIBRATING", "message": msg_text, "persist_seconds": 0.0}

    # ===== After calibration: scores (binary GOOD/BAD) =====
    mu = {k: base[k]["mu"] for k in base}
    sd = {k: base[k]["sd"] for k in base}

    slouch, slouch_score_ema_new, side_tilt_score, new_state = slouch_score_binary(
        neck_deg, torso_deg, delta_deg, head_fwd, shoulder_ratio,
        interseg_deg, shoulder_line_deg, hip_line_deg, lat_shift, chin_chest,
        mu, sd, slouch_score_ema
    )
    slouch_score_ema = slouch_score_ema_new

    # transition tracking
    if new_state != current_state:
        prev_state = current_state
        current_state = new_state
        state_change_time = time.time()

    persist_seconds = round(time.time() - state_change_time, 2)

    out = {
        "neck_deg": neck_deg, "torso_deg": torso_deg, "delta_deg": delta_deg,
        "chin_chest": chin_chest, "head_fwd": head_fwd, "ear_over_hip": ear_over_hip,
        "shoulder_ratio": shoulder_ratio, "interseg_deg": interseg_deg,
        "shoulder_line_deg": shoulder_line_deg, "hip_line_deg": hip_line_deg, "lat_shift": lat_shift,
        "slouch_score_ema": None if slouch_score_ema is None else round(slouch_score_ema, 3),
        "state": current_state, "persist_seconds": persist_seconds, "visibility_ok": bool(vis_ok),
        "params": {"version": "binary", "bad_cut": BAD_CUT, "side_tilt_cut": SIDE_TILT_CUT, "ema_alpha": EMA_ALPHA, "calib_seconds": calib_seconds},
        "_sho_x": float(SHO[0]), "_hip_x": float(HIP[0]), "_torso_len_px": float(dist(HIP, SHO)),
        "calibrating": False
    }

    # tip + AI message
    tip_text = make_tip_binary(current_state)
    ai_msg = maybe_ai_message(
        "ENTERED_BAD" if (prev_state != "BAD" and current_state == "BAD" and persist_seconds <= 0.3)
        else "CORRECTED_TO_GOOD" if (prev_state == "BAD" and current_state == "GOOD" and persist_seconds <= 0.3)
        else None,
        out, mu, sd, side_tilt_score, tip_text
    )

    # publish
    latest_dbg = out | {"ai_message": ai_msg}
    latest_min = {"status": current_state, "message": ai_msg, "persist_seconds": persist_seconds}
    return {"status": current_state, "message": ai_msg, "persist_seconds": persist_seconds}

# ============== Frame ingest endpoint for the frontend ==============
@app.post("/ingest_frame")
async def ingest_frame(frame: UploadFile = File(...)):
    data = await frame.read()
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"ok": False, "error": "decode_failed"}, status_code=400)
    res = process_frame_from_array(img)  # runs full pipeline
    try:
        status = res.get("status", "unknown")
        message = res.get("message", "")
        persist = float(res.get("persist_seconds", 0.0))
        # keep both /latest and /latest_debug in sync
        global latest_min, latest_dbg
        latest_min = {"status": status, "message": message, "persist_seconds": persist}
        latest_dbg = {"state": status, "calibrating": False, "ai_message": message}
        print(f"[/latest sync] {status} | {persist}s | {message[:60]}")
    except Exception as e:
        print(f"[/latest sync error] {e}")
    return {"ok": True, **res}

# ============== Entrypoint ==============
if __name__ == "__main__":
    api_thread = threading.Thread(target=start_api_server, daemon=True)
    api_thread.start()
    # keep process alive to serve endpoints
    while True:
        time.sleep(3600)
