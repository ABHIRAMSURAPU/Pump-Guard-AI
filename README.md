# PumpGuard AI – IoT-Based Predictive Maintenance System for Water Pumps

**PumpGuard AI** is an IoT-based water pump monitoring and maintenance support system designed to monitor operating conditions, identify abnormal behavior, and improve pump safety through real-time sensor monitoring and automated alerts.

The system integrates multiple sensors with an ESP32 microcontroller, a Python Flask backend, an SQLite database, and a web-based dashboard.

## Project Overview

Water pumps can experience abnormal operating conditions due to temperature variations, excessive vibration, electrical current changes, and changes in motor speed.

PumpGuard AI monitors these parameters using IoT sensors and provides a centralized dashboard to visualize sensor readings, track historical data, monitor pump health, and respond to configured safety conditions.

## Key Features

- Real-time pump condition monitoring
- Temperature and humidity measurement
- Vibration monitoring
- Electrical current measurement
- Motor RPM monitoring
- Web-based monitoring dashboard
- Pump Start/Stop controls
- Manual alarm activation
- Automatic safety alarms for configured temperature and vibration faults
- Historical sensor data visualization
- SQLite-based data storage
- Demo simulation mode and ESP32 Live mode
- Sensor connectivity and status monitoring

## System Architecture

```text
DHT11 ──────────┐
MPU6050 ────────┤
ACS712 ─────────┤
Hall Sensor ────┘
       |
       v
      ESP32
       |
    Wi-Fi / HTTP
       |
       v
  Flask Backend
       |
       v
 SQLite Database
       |
       v
 Web Dashboard
       |
       ├── Overview
       ├── Equipment
       ├── Insights
       └── Alerts
```

## Hardware Components

| Component | Purpose |
|---|---|
| ESP32 | Microcontroller and Wi-Fi communication |
| DHT11 | Temperature and humidity monitoring |
| MPU6050 | Vibration and acceleration monitoring |
| ACS712 | Electrical current measurement |
| A3144 Hall Sensor | Motor RPM measurement |
| Relay Module | Pump control |
| Buzzer | Alarm indication |
| LEDs | System status indication |

## Software Technologies

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Charts | SVG |
| Firmware | Arduino C++ |
| Communication | Wi-Fi, HTTP, JSON |
| Testing | Python unittest, Node.js syntax checks |

## Dashboard Modules

### 1. Overview
Displays the overall pump operating condition, system connectivity, and health information.

### 2. Equipment
Displays individual sensor readings, including temperature, vibration, current draw, and motor RPM.

### 3. Insights
Provides historical sensor readings and graphical trends to help analyze pump operating conditions.

### 4. Alerts
Displays manual alerts and automatic safety alarms, helping operators identify abnormal operating conditions.

## Pump and Alarm Logic

PumpGuard AI supports separate pump control and alarm functionality.

- **Start:** Activates the pump through the relay control system.
- **Stop:** Stops the pump through the relay control system.
- **Raise Alert:** Activates the manual alarm without changing the pump state.
- **Safety Fault:** Configured temperature or vibration safety faults trigger the safety alarm and pump shutdown.

The relay module uses active-low logic.

## ESP32 Pin Configuration

| Component | ESP32 GPIO |
|---|---|
| DHT11 Data | GPIO 19 |
| MPU6050 SDA | GPIO 21 |
| MPU6050 SCL | GPIO 22 |
| ACS712 Analog Output | GPIO 34 |
| Hall Sensor | GPIO 27 |
| Relay | GPIO 26 |
| Buzzer | GPIO 25 |
| LED 1 | GPIO 32 |
| LED 2 | GPIO 33 |

Refer to `README.md` wiring documentation and `PumpMonitor.ino` for the firmware implementation and connection details.

## Operating Modes

**Demo Mode**

Generates simulated sensor readings for testing and demonstration purposes. Simulated readings are clearly labelled.

**Live Mode**

Receives actual sensor readings from the ESP32 through Wi-Fi and HTTP communication. Missing sensor signals are reported instead of being replaced with invented values.

## Installation and Setup

### Prerequisites

- Python 3.x
- pip
- Git
- ESP32 development board
- Arduino IDE (for firmware development)

### 1. Clone the repository

```bash
git clone https://github.com/ABHIRAMSURAPU/Pump-Guard-AI.git
```

### 2. Navigate to the project directory

```bash
cd Pump-Guard-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Flask application

```bash
python app.py
```

### 6. Open the dashboard

Visit:

```text
http://127.0.0.1:5001/dashboard
```

The database is managed by the application using SQLite.

## ESP32 Firmware Setup

1. Open `PumpMonitor.ino` in Arduino IDE.
2. Install the required sensor and ESP32 libraries.
3. Configure your Wi-Fi credentials.
4. Configure the Flask server address to match your network.
5. Verify the GPIO connections.
6. Select the appropriate ESP32 board and COM port.
7. Compile and upload the firmware.

**Note:** The computer and ESP32 should be connected to a network that allows communication between them. Use the computer's LAN IP address instead of `127.0.0.1` in the ESP32 configuration.

Do not commit Wi-Fi passwords or other credentials to GitHub.

## Testing

The project includes automated backend tests and JavaScript syntax validation.

Run Python tests:

```bash
python -m unittest
```

Check JavaScript syntax:

```bash
node --check app.js
```

The current development version has passed 21 Python tests and a JavaScript syntax check.

Physical hardware behavior, including buzzer operation and firmware compilation, requires separate verification.

## Current Implementation Status

The current prototype implements IoT-based condition monitoring using configured safety thresholds and a calculated health score based on temperature and vibration.

Current measurement is displayed separately and is not included in the health score.

**Machine Learning Status:** Despite the PumpGuard AI name, the current application does not yet integrate a trained machine learning model. Historical sensor data and condition monitoring provide a foundation for future ML-based fault prediction.

## Future Enhancements

- Integration of a trained machine learning fault prediction model
- Predictive maintenance using historical sensor datasets
- Advanced anomaly detection
- Enhanced notification mechanisms
- Multi-pump monitoring
- Cloud-based IoT monitoring
- Maintenance scheduling and reporting

## Project Structure

```text
Pump-Guard-AI/
│
├── app.py
├── app.js
├── index.html
├── styles.css
├── test_app.py
├── PumpMonitor.ino
├── requirements.txt
├── README.md
│
├── models/
│   └── pump_fault_model.joblib
│
└── logs/
```

*The actual repository may contain additional files and folders.*

## Project Objective

The primary objective of PumpGuard AI is to develop an IoT-based monitoring platform that helps identify abnormal water pump operating conditions, improves operational visibility, and supports timely maintenance decisions.

---

**Project:** PumpGuard AI – IoT and Machine Learning Based Predictive Maintenance System for Water Pumps

**Department:** Computer Science and Engineering (Artificial Intelligence and Machine Learning)

**Academic Year:** 2026–2027
