import os
import csv
import time
import threading
import cv2
from datetime import datetime
from flask import Flask, render_template, jsonify, request
from main import predict_all

app = Flask(__name__)

# Active folder asset and hardware tracks
IMAGE_PATH = "static/latest.jpg"
LOG_FILE_PATH = "logs/predictions.csv"

os.makedirs(os.path.dirname(IMAGE_PATH), exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)

# ----------------------------------------------------------------------
# GLOBAL TELEMETRY STATES (Driven 100% by your Physical ESP8266)
# ----------------------------------------------------------------------
live_sensors = {
    "temp": 0.0, 
    "humidity": 0.0, 
    "water_level": 0.0, 
    "light": 0.0
}
last_hardware_ping = None

# ----------------------------------------------------------------------
# BACKGROUND THREAD 1: PHYSICAL EXTERNAL CAMERA STREAMER (OpenCV)
# ----------------------------------------------------------------------
def external_camera_capture_worker():
    """Runs continuously in the background to fetch frames from your external camera.
    Saves frames to static/latest.jpg so PyTorch cascades can read them seamlessly.
    """
    print("📸 DEPLOYED: External Camera streaming thread initialized.")
    cap = cv2.VideoCapture(0)  # Targets your primary local hardware optical sensor
    
    if not cap.isOpened():
        print("❌ Error: External camera capture device index could not be opened.")
        return

    while True:
        try:
            ret, frame = cap.read()
            if ret:
                cv2.imwrite(IMAGE_PATH, frame)
        except Exception as e:
            print(f"⚠️ External camera capture error: {str(e)}")
        
        time.sleep(2)  # Snapshot sampling interval duration

    cap.release()

# ----------------------------------------------------------------------
# BACKGROUND THREAD 2: HISTORICAL DATABASE WRITER (CSV)
# ----------------------------------------------------------------------
def analytical_csv_logger_worker():
    """Runs in the background to log active telemetry states to your CSV database."""
    print("📊 DEPLOYED: Analytical historical CSV logger thread initialized.")
    while True:
        try:
            if os.path.exists(IMAGE_PATH) and last_hardware_ping is not None:
                result = predict_all(IMAGE_PATH)
                if result["family"] != "Unknown":
                    file_exists = os.path.exists(LOG_FILE_PATH)
                    
                    with open(LOG_FILE_PATH, mode="a", newline="", encoding="utf-8") as f:
                        headers = ["timestamp", "family", "subtype", "disease", "confidence", "temp", "humidity", "water_level"]
                        writer = csv.DictWriter(f, fieldnames=headers)
                        
                        if not file_exists or os.stat(LOG_FILE_PATH).st_size == 0:
                            writer.writeheader()
                            
                        writer.writerow({
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "family": result["family"],
                            "subtype": result["subtype"],
                            "disease": result["disease"],
                            "confidence": result["disease_conf"],
                            "temp": live_sensors["temp"],
                            "humidity": live_sensors["humidity"],
                            "water_level": live_sensors["water_level"]
                        })
        except Exception as e:
            print(f"⚠️ CSV Log Engine Error: {str(e)}")
            
        time.sleep(15)  # Appends a data marker sequence every 15 seconds

# ----------------------------------------------------------------------
# PHYSICAL ESP8266 TELEMETRY INGESTION ENDPOINT
# ----------------------------------------------------------------------
@app.route("/upload", methods=["POST"])
def upload():
    """Listens for HTTP POST parameter payloads fired from your physical ESP8266."""
    global live_sensors, last_hardware_ping
    try:
        if "temp" in request.form: live_sensors["temp"] = round(float(request.form.get("temp")), 1)
        if "humidity" in request.form: live_sensors["humidity"] = round(float(request.form.get("humidity")), 1)
        if "water_level" in request.form: live_sensors["water_level"] = round(float(request.form.get("water_level")), 1)
        if "light" in request.form: live_sensors["light"] = round(float(request.form.get("light")), 1)
            
        last_hardware_ping = datetime.now()
        print(f"🔌 [ESP8266 TELEMETRY]: Ingested Successfully at {last_hardware_ping.strftime('%H:%M:%S')}!")
        return "Telemetry Received", 200
    except Exception as e:
        print(f"❌ Error decoding incoming ESP8266 stream: {str(e)}")
        return "Ingestion Error", 500

# ----------------------------------------------------------------------
# USER UI INTERFACE GATEWAYS
# ----------------------------------------------------------------------
@app.route("/")
def home():
    """Serves the main frontend dashboard layout structure instantly."""
    # Create empty mock data so the index.html loads without crashing or waiting for AI
    placeholder_data = {
        "family": "Scanning...",
        "subtype": "N/A",
        "disease": "Analyzing...",
        "confidence": 0.0,
        "disease_conf": 0.0
    }
    # Render the layout immediately! No more waiting for PyTorch models.
    return render_template("index.html", data=placeholder_data)
@app.route("/data")
def data():
    """Feeds dynamic AJAX JSON updates to index.html polling scripts."""
    result = predict_all(IMAGE_PATH)
    family = result["family"]
    
    # 1. Biological crop timeline thresholds
    base_days = {"Radish": 4.0, "Mustard": 5.0, "Fenugreek": 6.0, "Pea": 9.0}
    total_expected_days = base_days.get(family, 5.0)

    # 2. Extract REAL physical ESP8266 metrics to apply growth penalties
    current_temp = live_sensors["temp"]
    current_moisture = live_sensors["water_level"]
    growth_multiplier = 1.0
    
    # Check if the ESP8266 has talked to the server yet
    if last_hardware_ping is not None:
        if current_temp < 22.0:
            growth_multiplier -= 0.15  
        if current_moisture < 45.0:
            growth_multiplier -= 0.25  

        simulated_age_days = int((time.time() % 40) / 10) + 1
        remaining_days = total_expected_days - simulated_age_days
        adjusted_remaining_days = round(remaining_days / growth_multiplier, 1)

        if adjusted_remaining_days <= 0:
            harvest_string = "Ready to Harvest! 🎉"
        else:
            harvest_string = f"{adjusted_remaining_days} Days Remaining"
            
        # Return real sensor numbers once hardware is live
        return {
            "family": family,
            "subtype": result["subtype"],
            "disease": result["disease"],
            "confidence": result["disease_conf"],
            "days_left": harvest_string, 
            "temp": f"{current_temp} °C",
            "humidity": f"{live_sensors['humidity']} %",
            "water_level": f"{current_moisture} %",
            "light": f"{live_sensors['light']} lx"
        }
    else:
        # 🛑 HARDWARE IS NOT CONNECTED YET: Send clean "Offline" placeholders
        return {
            "family": family if family != "Unknown" else "Scanning...",
            "subtype": result["subtype"],
            "disease": result["disease"],
            "confidence": result["disease_conf"],
            "days_left": "Awaiting Hardware Ping...", 
            "temp": "Offline 🔌",
            "humidity": "Offline 🔌",
            "water_level": "Offline 🔌",
            "light": "Offline 🔌"
        }
@app.route("/api/history")
def history():
    """Serves analytical historical metrics logs straight to your frontend log lists."""
    if not os.path.exists(LOG_FILE_PATH):
        return jsonify([])
    rows = []
    try:
        with open(LOG_FILE_PATH, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader: rows.append(row)
    except Exception as e:
        print(f"⚠️ Log reading exception: {str(e)}")
    return jsonify(rows[-10:])

@app.route("/api/status")
def status():
    return jsonify({
        "status": "Operational",
        "camera_connected": os.path.exists(IMAGE_PATH),
        "esp8266_connected": last_hardware_ping is not None
    })

# ----------------------------------------------------------------------
# ENGINE STARTUP BOOTSTRAP
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Thread 1: Start physical external camera frame ingestion worker 
    cam_thread = threading.Thread(target=external_camera_capture_worker, daemon=True)
    cam_thread.start()
    
    # Thread 2: Start physical CSV history database logging worker
    log_thread = threading.Thread(target=analytical_csv_logger_worker, daemon=True)
    log_thread.start()
    
    # Fire up your main web server engine (host="0.0.0.0" allows the ESP8266 to discover your computer!)
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)