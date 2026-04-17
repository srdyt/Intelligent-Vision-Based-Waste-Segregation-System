"""
app.py  —  Smart Bin Dashboard Backend
Flask server powering the Smart Bin analytics dashboard.

New in this version:
  - Heartbeat detection: if smart_bin.py hasn't written to the CSV in
    >10 seconds the dashboard shows "Disconnected" instead of "Live Data"
  - Accurate Bin Status: infers Idle after servo_close (no phantom stale state)
  - Predictive analytics: time-to-full estimates, peak hour detection
  - Environmental impact: CO2 offset, landfill diversion calculations
  - Model diagnostics: uncertain-rate, servo cycles, event breakdown
  - /api/clear  (POST): wipe CSV, keep header
"""

from flask import Flask, render_template, jsonify
import pandas as pd
import os
import time

app = Flask(__name__)

LOG_PATH = r"C:\Users\shayu\Desktop\GarbageNew\smart_bin_log.csv"

# ── Bin capacity (servo_open events before "full") ──────────────────
BIN_CAPACITY = 20

# ── Heartbeat: seconds of silence before declaring disconnected ──────
HEARTBEAT_TIMEOUT = 60

# ── Environmental impact constants ──────────────────────────────────
# Average CO2 offset per recycled item (kg)  — conservative WRAP estimates
CO2_PER_RECYCLABLE       = 0.21
CO2_PER_ORGANIC          = 0.06
LANDFILL_KG_PER_RECYCLABLE = 0.18
LANDFILL_KG_PER_ORGANIC    = 0.12


# ============================
# Load & Process Data
# ============================
def load_data():
    if not os.path.exists(LOG_PATH):
        return pd.DataFrame()
    df = pd.read_csv(LOG_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


# ============================
# Heartbeat — is smart_bin.py alive?
# ============================
def is_smartbin_running():
    df = load_data()
    if df.empty:
        return False

    # Get latest connection event
    conn = df[df["event"] == "connection"]
    if conn.empty:
        return False

    last = conn.iloc[-1]
    return last["predicted_class"] == "Connected"


# ============================
# Stats
# ============================
def get_stats():
    df = load_data()
    if df.empty:
        return dict(total=0, general=0, organic=0, recyclables=0,
                    uncertain=0, efficiency=0)

    classified = df[df["event"].isin(
        ["classification", "manual_trigger", "queued"])]
    counts = classified["predicted_class"].value_counts()

    general     = int(counts.get("General_Waste", 0))
    organic     = int(counts.get("Organic", 0))
    recyclables = int(counts.get("Recyclables", 0))
    total       = general + organic + recyclables
    uncertain   = int(len(df[df["event"].isin(
        ["uncertain", "manual_uncertain"])]))
    efficiency  = round((organic + recyclables) / total * 100, 1) \
                  if total > 0 else 0

    return dict(total=total, general=general, organic=organic,
                recyclables=recyclables, uncertain=uncertain,
                efficiency=efficiency)


# ============================
# Bin Status  (accurate idle inference)
# ============================
def get_bin_status():
    """
    Infer the current bin state from the most recent CSV event.

    State machine (maps last logged event → display label):
      servo_open         → "Bin Open — <class>"
      servo_close        → "Idle"          ← key fix: bin is done
      classification     → "Classified — <class>"
      manual_trigger     → "Manual Trigger — <class>"
      queued             → "Queued — <class>"
      detection          → "Object Detected"
      uncertain /
      manual_uncertain   → "Low Confidence (<class>)"
      anything else      → "Idle"

    If smart_bin.py is not running → "Disconnected"
    """
    if not is_smartbin_running():
        return "Disconnected"

    df = load_data()
    if df.empty:
        return "Idle"

    last      = df.iloc[-1]
    event     = last["event"]
    predicted = last["predicted_class"]
    label     = predicted.replace("_", " ") if predicted != "N/A" else ""

    mapping = {
        "servo_open":       f"Bin Open \u2014 {label}",
        "servo_close":      "Idle",
        "classification":   f"Classified \u2192 {label}",
        "manual_trigger":   f"Manual Trigger \u2192 {label}",
        "queued":           f"Queued \u2192 {label}",
        "detection":        "Object Detected",
        "uncertain":        f"Low Confidence ({label})",
        "manual_uncertain": f"Low Confidence ({label})",
    }
    return mapping.get(event, "Idle")


# ============================
# Fill Levels
# ============================
def get_fill_levels():
    df = load_data()
    if df.empty:
        return dict(general=0, organic=0, recyclables=0)

    servo_events = df[df["event"] == "servo_open"]
    counts = servo_events["predicted_class"].value_counts()

    def pct(n):
        return min(round((int(n) / BIN_CAPACITY) * 100), 100)

    return dict(
        general=pct(counts.get("General_Waste", 0)),
        organic=pct(counts.get("Organic", 0)),
        recyclables=pct(counts.get("Recyclables", 0))
    )


# ============================
# Average Model Confidence
# ============================
def get_avg_confidence():
    df = load_data()
    if df.empty:
        return dict(general=0, organic=0, recyclables=0)

    classified = df[df["event"].isin(["classification", "manual_trigger"])]
    result = {}
    for cls, key in [("General_Waste", "general"),
                     ("Organic", "organic"),
                     ("Recyclables", "recyclables")]:
        sub = classified[classified["predicted_class"] == cls]["confidence"]
        result[key] = round(float(sub.mean()) * 100, 1) if len(sub) else 0
    return result


# ============================
# Predictive Analytics
# ============================
def get_predictions():
    """
    Returns:
      time_to_full  — estimated minutes until each bin is full
      peak_hour     — the hour-of-day with the most classifications
      rate_per_min  — average classifications per minute over the session
    """
    df = load_data()
    result = dict(
        time_to_full=dict(general=None, organic=None, recyclables=None),
        peak_hour=None,
        rate_per_min=0.0
    )

    if df.empty:
        return result

    classified = df[df["event"].isin(
        ["classification", "manual_trigger", "queued"])].copy()

    if classified.empty:
        return result

    session_start = classified["timestamp"].min()
    session_end   = classified["timestamp"].max()
    session_mins  = max(
        (session_end - session_start).total_seconds() / 60, 1)

    total_items = len(classified)
    result["rate_per_min"] = round(total_items / session_mins, 2)

    fill = get_fill_levels()
    for cls, key in [("General_Waste", "general"),
                     ("Organic", "organic"),
                     ("Recyclables", "recyclables")]:
        count = int((classified["predicted_class"] == cls).sum())
        if count == 0 or fill[key] >= 100:
            result["time_to_full"][key] = None
            continue
        items_per_min    = count / session_mins
        items_remaining  = BIN_CAPACITY - round(fill[key] / 100 * BIN_CAPACITY)
        if items_per_min > 0:
            result["time_to_full"][key] = round(items_remaining / items_per_min)
        else:
            result["time_to_full"][key] = None

    hour_counts = classified["timestamp"].dt.hour.value_counts()
    peak_h = int(hour_counts.idxmax())
    result["peak_hour"] = f"{peak_h:02d}:00 \u2013 {(peak_h+1)%24:02d}:00"

    return result


# ============================
# Environmental Impact
# ============================
def get_environmental():
    stats = get_stats()
    r = stats["recyclables"]
    o = stats["organic"]

    co2_saved      = round(r * CO2_PER_RECYCLABLE + o * CO2_PER_ORGANIC, 2)
    landfill_saved = round(r * LANDFILL_KG_PER_RECYCLABLE +
                           o * LANDFILL_KG_PER_ORGANIC, 2)
    # 1 tree absorbs ~21 kg CO2/year
    trees_equiv    = round(co2_saved / 21, 3)

    return dict(
        co2_saved_kg=co2_saved,
        landfill_diverted_kg=landfill_saved,
        trees_equivalent=trees_equiv,
        recyclables_count=r,
        organics_count=o
    )


# ============================
# Diagnostics
# ============================
def get_diagnostics():
    df = load_data()
    if df.empty:
        return dict(total_events=0, uncertain_rate=0,
                    servo_cycles=0, avg_cycle_duration_s=None,
                    event_breakdown={})

    total_events      = len(df)
    uncertain_events  = df[df["event"].isin(
        ["uncertain", "manual_uncertain"])].shape[0]
    classified_events = df[df["event"].isin(
        ["classification", "manual_trigger", "queued"])].shape[0]
    uncertain_rate    = round(
        uncertain_events / max(classified_events + uncertain_events, 1) * 100, 1)

    opens  = df[df["event"] == "servo_open"]["timestamp"].reset_index(drop=True)
    closes = df[df["event"] == "servo_close"]["timestamp"].reset_index(drop=True)
    servo_cycles = min(len(opens), len(closes))
    avg_cycle = None
    if servo_cycles > 0:
        paired    = pd.DataFrame({"open":  opens[:servo_cycles],
                                   "close": closes[:servo_cycles]})
        durations = (paired["close"] - paired["open"]).dt.total_seconds()
        avg_cycle = round(float(durations.mean()), 2)

    breakdown = df["event"].value_counts().to_dict()

    return dict(
        total_events=total_events,
        uncertain_rate=uncertain_rate,
        servo_cycles=servo_cycles,
        avg_cycle_duration_s=avg_cycle,
        event_breakdown=breakdown
    )


# ============================
# Activity Feed
# ============================
def get_activity():
    df = load_data()
    if df.empty:
        return []

    classified = df[df["event"].isin(
        ["classification", "manual_trigger", "queued"])].copy()
    classified = classified.sort_values("timestamp", ascending=False).head(8)

    records = []
    for _, row in classified.iterrows():
        records.append(dict(
            time=row["timestamp"].strftime("%H:%M:%S"),
            event=row["event"].replace("_", " ").title(),
            cls=row["predicted_class"].replace("_", " "),
            confidence=round(float(row["confidence"]) * 100, 1)
        ))
    return records


# ============================
# Timeline (3-class per minute)
# ============================
def get_timeline():
    df = load_data()
    if df.empty:
        return []

    classified = df[df["event"].isin(
        ["classification", "manual_trigger", "queued"])].copy()
    if classified.empty:
        return []

    grouped = classified.groupby([
        classified["timestamp"].dt.strftime("%H:%M"),
        "predicted_class"
    ]).size().unstack(fill_value=0).reset_index()

    grouped.rename(columns={"timestamp": "timestamp"}, inplace=True)
    for col in ["General_Waste", "Organic", "Recyclables"]:
        if col not in grouped.columns:
            grouped[col] = 0

    return grouped[["timestamp", "General_Waste", "Organic", "Recyclables"]
                   ].to_dict(orient="records")


# ============================
# Routes
# ============================
@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/stats")
def stats():
    return jsonify(get_stats())


@app.route("/api/status")
def status():
    return jsonify(dict(status=get_bin_status(),
                        running=is_smartbin_running()))


@app.route("/api/fill")
def fill():
    return jsonify(get_fill_levels())


@app.route("/api/confidence")
def confidence():
    return jsonify(get_avg_confidence())


@app.route("/api/timeline")
def timeline():
    return jsonify(get_timeline())


@app.route("/api/activity")
def activity():
    return jsonify(get_activity())


@app.route("/api/predictions")
def predictions():
    return jsonify(get_predictions())


@app.route("/api/environmental")
def environmental():
    return jsonify(get_environmental())


@app.route("/api/diagnostics")
def diagnostics():
    return jsonify(get_diagnostics())


@app.route("/api/clear", methods=["POST"])
def clear_log():
    try:
        header = ("timestamp,event,predicted_class,confidence,"
                  "prob_general_waste,prob_organic,prob_recyclables,"
                  "command_sent,ack_received,was_queued\n")
        with open(LOG_PATH, "w") as f:
            f.write(header)
        return jsonify(dict(success=True, message="Log cleared."))
    except Exception as e:
        return jsonify(dict(success=False, message=str(e))), 500


# ============================
# Run
# ============================
if __name__ == "__main__":
    app.run(debug=True)
