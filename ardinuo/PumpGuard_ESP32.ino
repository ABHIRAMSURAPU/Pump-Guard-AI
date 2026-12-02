#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <DHT.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <math.h>

// =====================================================
// WIFI
// =====================================================
// Update these if your network credentials have changed.
const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_URL = "http://192.168.29.126:5001/api/readings";


// =====================================================
// PIN DEFINITIONS
// =====================================================

#define DHT_PIN 19
#define DHT_TYPE DHT11  // Change to DHT22 if your sensor is DHT22
#define ACS712_PIN 34
#define HALL_PIN 27

#define SDA_PIN 21
#define SCL_PIN 22

#define RELAY_PIN 26
#define BUZZER_PIN 25
#define GREEN_LED_PIN 32
#define RED_LED_PIN 33


// =====================================================
// RELAY / REMOTE PUMP CONTROL
// =====================================================

// ACTIVE-LOW relay
// LOW  = Relay ON  = Pump ON
// HIGH = Relay OFF = Pump OFF

#define RELAY_ON  LOW
#define RELAY_OFF HIGH

bool pumpRequested = false;
bool pumpRunning = false;
bool emergencyStop = false;
bool remoteAlarmActive = false;
float vibrationCriticalThreshold = 8.0f;
float temperatureCriticalThreshold = 75.0f;

// Require repeat samples before a safety trip so one noisy startup sample
// does not drop the relay. Temperature trips after 2 valid readings;
// vibration trips after 3 consecutive readings above its configured limit.
static uint8_t highTemperatureSamples = 0;
static uint8_t highVibrationSamples = 0;
static const uint8_t TEMP_TRIP_CONFIRM_SAMPLES = 2;
static const uint8_t VIBRATION_TRIP_CONFIRM_SAMPLES = 3;

String lastCommand = "NONE";

unsigned long lastControlPoll = 0;

const unsigned long CONTROL_POLL_INTERVAL = 1000;


// =====================================================
// OBJECTS
// =====================================================

DHT dht(DHT_PIN, DHT_TYPE);

Adafruit_MPU6050 mpu;


// =====================================================
// ACS712 CALIBRATION
// =====================================================

// IMPORTANT: These values must match your physical hardware.
// 1.5 means the voltage divider reduces the ACS712 output by 1/1.5
// before it reaches ESP32 GPIO34. Confirm this from your resistor values.
// This sketch assumes the ACS712-5A variant (185 mV/A).
#define ACS_DIVIDER_FACTOR 1.5f
#define ACS_SENSITIVITY_MV_PER_A 185.0f
#define ACS_CALIBRATION_SAMPLES 1500
#define ACS_READ_SAMPLES 200
#define ACS_ZERO_DEADBAND_A 0.05f

float acsZeroOffsetMilliVolts = 0.0f;
float currentAmps = 0.0f;
bool currentSensorOk = false;

// =====================================================
// HALL
// =====================================================

volatile unsigned long hallPulses = 0;

unsigned long previousRPMTime = 0;

float rpm = 0.0;

const int PULSES_PER_REVOLUTION = 1;


// =====================================================
// HALL INTERRUPT
// =====================================================

void IRAM_ATTR hallISR()
{
  hallPulses++;
}


// =====================================================
// RELAY CONTROL
// =====================================================

void setRelay(bool on)
{
  digitalWrite(
    RELAY_PIN,
    on ? RELAY_ON : RELAY_OFF
  );

  pumpRunning = on;
}


// =====================================================
// EXTRACT COMMAND FROM FLASK
// =====================================================

String extractPumpCommand(const String& response)
{
  int pos =
    response.indexOf("\"COMMAND\"");

  if (pos < 0)
  {
    pos =
      response.indexOf("\"command\"");
  }

  if (pos < 0)
  {
    return "NONE";
  }


  int colon =
    response.indexOf(
      ':',
      pos
    );

  if (colon < 0)
  {
    return "NONE";
  }


  int firstQuote =
    response.indexOf(
      '"',
      colon + 1
    );

  if (firstQuote < 0)
  {
    return "NONE";
  }


  int secondQuote =
    response.indexOf(
      '"',
      firstQuote + 1
    );

  if (secondQuote < 0)
  {
    return "NONE";
  }


  String command =
    response.substring(
      firstQuote + 1,
      secondQuote
    );


  command.trim();

  command.toUpperCase();


  if (
    command == "START" ||
    command == "STOP" ||
    command == "EMERGENCY_STOP"
  )
  {
    return command;
  }


  return "NONE";
}

float extractJsonNumber(const String& response, const char* key, float fallback)
{
  String marker = String("\"") + key + "\":";
  int start = response.indexOf(marker);
  if (start < 0) return fallback;
  start += marker.length();
  while (start < response.length() && response[start] == ' ') start++;
  int end = start;
  while (end < response.length() && (response[end] == '-' || response[end] == '.' || (response[end] >= '0' && response[end] <= '9'))) end++;
  if (end == start) return fallback;
  return response.substring(start, end).toFloat();
}


// =====================================================
// POLL FLASK FOR PUMP COMMAND
// =====================================================

void pollPumpCommand()
{
  if (
    WiFi.status() !=
    WL_CONNECTED
  )
  {
    return;
  }


  unsigned long now =
    millis();


  if (
    now - lastControlPoll <
    CONTROL_POLL_INTERVAL
  )
  {
    return;
  }


  lastControlPoll =
    now;


  HTTPClient controlHttp;

  controlHttp.setTimeout(3000);


  const char* CONTROL_URL = "http://192.168.29.126:5001/api/pump/control?machine_id=PUMP-001";


  Serial.println();
  Serial.println(
    "Checking Flask pump command..."
  );


  if (
    !controlHttp.begin(
      CONTROL_URL
    )
  )
  {
    Serial.println(
      "Control HTTP begin failed."
    );

    return;
  }


  int responseCode =
    controlHttp.GET();


  Serial.print(
    "Control HTTP Response: "
  );

  Serial.println(
    responseCode
  );


  if (
    responseCode == 200
  )
  {
    String response =
      controlHttp.getString();

    vibrationCriticalThreshold = extractJsonNumber(response, "vibration_critical", vibrationCriticalThreshold);
    temperatureCriticalThreshold = extractJsonNumber(response, "temperature_critical", temperatureCriticalThreshold);
    remoteAlarmActive = response.indexOf("\"alarm_active\":true") >= 0;


    Serial.print(
      "Control Response: "
    );

    Serial.println(
      response
    );


    String command =
      extractPumpCommand(
        response
      );


    // ================================================
    // START
    // ================================================

    if (
      command == "START"
    )
    {
      lastCommand =
        command;


      Serial.println();
      Serial.println(
        "FLASK COMMAND: START"
      );


      if (!emergencyStop)
      {
        pumpRequested =
          true;


        Serial.println(
          "RELAY: ON"
        );

        Serial.println(
          "PUMP: ON"
        );
      }
      else
      {
        Serial.println(
          "START blocked: emergency stop active."
        );
      }
    }


    // ================================================
    // STOP
    // ================================================

    else if (
      command == "STOP"
    )
    {
      lastCommand =
        command;


      emergencyStop =
        false;


      pumpRequested =
        false;


      setRelay(
        false
      );


      Serial.println();
      Serial.println(
        "FLASK COMMAND: STOP"
      );

      Serial.println(
        "RELAY: OFF"
      );

      Serial.println(
        "PUMP: OFF"
      );
    }


    // ================================================
    // EMERGENCY STOP
    // ================================================

    else if (
      command ==
      "EMERGENCY_STOP"
    )
    {
      lastCommand =
        command;


      emergencyStop =
        true;


      pumpRequested =
        false;


      setRelay(
        false
      );


      Serial.println();
      Serial.println(
        "FLASK COMMAND: EMERGENCY_STOP"
      );

      Serial.println(
        "EMERGENCY STOP"
      );

      Serial.println(
        "RELAY: OFF"
      );

      Serial.println(
        "PUMP: OFF"
      );
    }
  }
  else
  {
    Serial.println(
      "Flask control request failed."
    );
  }


  controlHttp.end();
}


// =====================================================
// APPLY REMOTE RELAY CONTROL
// =====================================================

void applyRemoteRelayControl(
  bool fault
)
{
  // Fault has highest priority

  if (fault)
  {
    setRelay(
      false
    );

    return;
  }


  // Emergency stop has second priority

  if (emergencyStop)
  {
    setRelay(
      false
    );

    return;
  }


  // Otherwise follow Flask command

  setRelay(
    pumpRequested
  );
}


// =====================================================
// ACS712 ZERO-CURRENT CALIBRATION
// =====================================================

void calibrateACS712()
{
  Serial.println();
  Serial.println("========================================");
  Serial.println("ACS712 ZERO-CURRENT CALIBRATION");
  Serial.println("Keep the pump OFF and ensure no current");
  Serial.println("flows through the ACS712 during this step.");
  Serial.println("========================================");

  // Allow the sensor output to settle before measuring its zero point.
  delay(2000);

  uint64_t totalMilliVolts = 0;
  int validSamples = 0;

  for (int i = 0; i < ACS_CALIBRATION_SAMPLES; i++)
  {
    // Read the actual ESP32 ADC pin voltage in millivolts.
    // Using the same ADC API for calibration and live readings avoids
    // relying on the idealized 3.3V / 4095 conversion.
    uint32_t adcMilliVolts = analogReadMilliVolts(ACS712_PIN);

    if (adcMilliVolts > 0 && adcMilliVolts < 3300)
    {
      totalMilliVolts += adcMilliVolts;
      validSamples++;
    }

    delay(2);
  }

  if (validSamples < (ACS_CALIBRATION_SAMPLES * 9 / 10))
  {
    currentSensorOk = false;
    Serial.println("ACS712 CALIBRATION FAILED: invalid ADC readings.");
    return;
  }

  acsZeroOffsetMilliVolts =
    (float)totalMilliVolts / (float)validSamples;

  currentSensorOk = true;

  Serial.print("ACS712 zero offset at ESP32 ADC: ");
  Serial.print(acsZeroOffsetMilliVolts, 2);
  Serial.println(" mV");

  Serial.print("Divider factor configured: ");
  Serial.println(ACS_DIVIDER_FACTOR, 3);

  Serial.print("Sensitivity configured: ");
  Serial.print(ACS_SENSITIVITY_MV_PER_A, 1);
  Serial.println(" mV/A (ACS712-5A assumption)");

  Serial.println("ACS712 zero-current calibration completed.");
  Serial.println("========================================");
}


// =====================================================
// SETUP
// =====================================================

void setup()
{
  Serial.begin(
    115200
  );


  delay(
    2000
  );


  Serial.println();

  Serial.println(
    "========================================"
  );

  Serial.println(
    "        PUMP HEALTH MONITOR"
  );

  Serial.println(
    "========================================"
  );


  // =================================================
  // OUTPUT PINS
  // =================================================

  pinMode(
    RELAY_PIN,
    OUTPUT
  );


  pinMode(
    BUZZER_PIN,
    OUTPUT
  );


  pinMode(
    GREEN_LED_PIN,
    OUTPUT
  );


  pinMode(
    RED_LED_PIN,
    OUTPUT
  );


  // IMPORTANT:
  // Relay OFF during startup

  digitalWrite(
    RELAY_PIN,
    RELAY_OFF
  );


  digitalWrite(
    BUZZER_PIN,
    LOW
  );


  digitalWrite(
    GREEN_LED_PIN,
    LOW
  );


  digitalWrite(
    RED_LED_PIN,
    LOW
  );


  pumpRequested =
    false;

  pumpRunning =
    false;

  emergencyStop =
    false;


  Serial.println(
    "Relay initialized: OFF"
  );


  // =================================================
  // DHT TEMPERATURE / HUMIDITY SENSOR
  // =================================================

  dht.begin();
  delay(2000);

  Serial.println();
  Serial.println("DHT sensor initialized on GPIO 19");


  // =================================================
  // I2C
  // =================================================

  Serial.println();

  Serial.println(
    "I2C initializing..."
  );


  Wire.begin(
    21,
    22
  );


  delay(
    100
  );


  Serial.println(
    "SDA: GPIO 21"
  );


  Serial.println(
    "SCL: GPIO 22"
  );


  // =================================================
  // MPU6050
  // =================================================

  Serial.println();

  Serial.println(
    "MPU6050 checking..."
  );


  if (
    mpu.begin(
      0x68,
      &Wire
    )
  )
  {
    Serial.println(
      "MPU6050: OK"
    );


    mpu.setAccelerometerRange(
      MPU6050_RANGE_8_G
    );


    mpu.setGyroRange(
      MPU6050_RANGE_500_DEG
    );


    mpu.setFilterBandwidth(
      MPU6050_BAND_21_HZ
    );


    Serial.println(
      "MPU6050 configuration: OK"
    );
  }
  else
  {
    Serial.println(
      "MPU6050: NOT FOUND"
    );


    Serial.println(
      "Check I2C connection."
    );
  }


  // =================================================
  // ACS712
  // =================================================

  analogReadResolution(12);
  analogSetPinAttenuation(ACS712_PIN, ADC_11db);

  calibrateACS712();

  Serial.println();
  Serial.println(currentSensorOk ? "ACS712: READY" : "ACS712: CALIBRATION ERROR");


  // =================================================
  // HALL
  // =================================================

  pinMode(
    HALL_PIN,
    INPUT_PULLUP
  );


  attachInterrupt(
    digitalPinToInterrupt(
      HALL_PIN
    ),
    hallISR,
    FALLING
  );


  Serial.println(
    "A3144 Hall Sensor: READY"
  );


  previousRPMTime =
    millis();


  // =================================================
  // WIFI
  // =================================================

  Serial.println();

  Serial.println(
    "Connecting to WiFi..."
  );


  WiFi.mode(
    WIFI_STA
  );


  WiFi.begin(
    WIFI_SSID,
    WIFI_PASSWORD
  );


  unsigned long wifiStart =
    millis();


  while (
    WiFi.status() !=
      WL_CONNECTED &&
    millis() -
      wifiStart < 15000
  )
  {
    delay(
      500
    );


    Serial.print(
      "."
    );
  }


  Serial.println();


  if (
    WiFi.status() ==
    WL_CONNECTED
  )
  {
    Serial.println(
      "WiFi CONNECTED"
    );


    Serial.print(
      "ESP32 IP: "
    );


    Serial.println(
      WiFi.localIP()
    );
  }
  else
  {
    Serial.println(
      "WiFi NOT CONNECTED"
    );


    Serial.println(
      "Sensor monitoring will continue."
    );
  }


  // =================================================
  // NORMAL INITIAL STATE
  // =================================================

  setRelay(
    false
  );


  digitalWrite(
    GREEN_LED_PIN,
    HIGH
  );


  digitalWrite(
    RED_LED_PIN,
    LOW
  );


  digitalWrite(
    BUZZER_PIN,
    LOW
  );


  Serial.println();

  Serial.println(
    "========================================"
  );

  Serial.println(
    "             SYSTEM READY"
  );

  Serial.println(
    "========================================"
  );

  Serial.println(
    "PUMP DEFAULT: OFF"
  );

  Serial.println(
    "Waiting for Flask START command..."
  );
}


// =====================================================
// LOOP
// =====================================================

void loop()
{
  // =================================================
  // DHT TEMPERATURE AND HUMIDITY
  // =================================================

  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();

  bool temperatureSensorOk =
    !isnan(temperature) &&
    temperature >= -40.0f &&
    temperature <= 125.0f;

  bool humiditySensorOk =
    !isnan(humidity) &&
    humidity >= 0.0f &&
    humidity <= 100.0f;


  // =================================================
  // ACS712 CURRENT MEASUREMENT
  // =================================================

  uint64_t totalADC = 0;
  uint64_t totalMilliVolts = 0;

  for (int i = 0; i < ACS_READ_SAMPLES; i++)
  {
    totalADC += analogRead(ACS712_PIN);
    totalMilliVolts += analogReadMilliVolts(ACS712_PIN);
    delayMicroseconds(200);
  }

  float averageADC =
    (float)totalADC / (float)ACS_READ_SAMPLES;

  // Average voltage measured directly at ESP32 GPIO34.
  float adcVoltageMilliVolts =
    (float)totalMilliVolts / (float)ACS_READ_SAMPLES;

  float sensorVoltage =
    adcVoltageMilliVolts / 1000.0f;

  // Convert module sensitivity to the ESP32 ADC side of the divider.
  // Example: 185 mV/A / 1.5 = 123.33 mV/A at the ADC pin.
  float sensitivityAtADCMilliVoltsPerAmp =
    ACS_SENSITIVITY_MV_PER_A / ACS_DIVIDER_FACTOR;

  if (currentSensorOk && sensitivityAtADCMilliVoltsPerAmp > 0.0f)
  {
    currentAmps =
      (adcVoltageMilliVolts - acsZeroOffsetMilliVolts) /
      sensitivityAtADCMilliVoltsPerAmp;

    // Small residual offset/noise around zero is treated as zero current.
    if (fabs(currentAmps) < ACS_ZERO_DEADBAND_A)
    {
      currentAmps = 0.0f;
    }
  }
  else
  {
    currentAmps = 0.0f;
  }


  // =================================================
  // MPU6050
  // =================================================

  sensors_event_t accel;

  sensors_event_t gyro;

  sensors_event_t temp;


  mpu.getEvent(
    &accel,
    &gyro,
    &temp
  );


  float ax =
    accel.acceleration.x;


  float ay =
    accel.acceleration.y;


  float az =
    accel.acceleration.z;


  float gx =
    gyro.gyro.x;


  float gy =
    gyro.gyro.y;


  float gz =
    gyro.gyro.z;


  // Remove the MPU6050's stationary gravity vector. The model and
  // configured vibration thresholds use vibration acceleration, not total
  // acceleration magnitude (~9.81 m/s² even when the pump is still).
  float rawAccelerationMagnitude =
    sqrt(
      ax * ax +
      ay * ay +
      az * az
    );
  float vibrationMagnitude =
    max(0.0f, rawAccelerationMagnitude - 9.80665f);


  // =================================================
  // RPM
  // =================================================

  unsigned long currentTime =
    millis();


  unsigned long pulses =
    0;


  if (
    currentTime -
      previousRPMTime >=
    1000
  )
  {
    noInterrupts();


    pulses =
      hallPulses;


    hallPulses =
      0;


    interrupts();


    rpm =
      (
        pulses *
        60.0
      ) /
      PULSES_PER_REVOLUTION;


    previousRPMTime =
      currentTime;


    // =================================================
    // DISPLAY
    // =================================================

    Serial.println();

    Serial.println(
      "----------------------------------------"
    );


    Serial.print(
      "Temperature : "
    );


    Serial.print(
      temperature,
      2
    );


    Serial.println(
      " °C"
    );

    Serial.print("Humidity    : ");
    if (humiditySensorOk) {
      Serial.print(humidity, 2);
      Serial.println(" %");
    } else {
      Serial.println("UNAVAILABLE");
    }

    Serial.print(
      "ACS712 ADC  : "
    );


    Serial.println(
      averageADC,
      0
    );


    Serial.print(
      "ACS Voltage : "
    );


    Serial.print(
      sensorVoltage,
      3
    );


    Serial.println(
      " V (ESP32 ADC pin)"
    );

    Serial.print("Current     : ");
    if (currentSensorOk)
    {
      Serial.print(currentAmps, 3);
      Serial.println(" A");
    }
    else
    {
      Serial.println("UNAVAILABLE - calibration failed");
    }


    Serial.println();


    Serial.println(
      "MPU6050:"
    );


    Serial.print(
      "ACC X : "
    );


    Serial.print(
      ax,
      3
    );


    Serial.println(
      " m/s²"
    );


    Serial.print(
      "ACC Y : "
    );


    Serial.print(
      ay,
      3
    );


    Serial.println(
      " m/s²"
    );


    Serial.print(
      "ACC Z : "
    );


    Serial.print(
      az,
      3
    );


    Serial.println(
      " m/s²"
    );


    Serial.print(
      "GYRO X: "
    );


    Serial.print(
      gx,
      3
    );


    Serial.println(
      " rad/s"
    );


    Serial.print(
      "GYRO Y: "
    );


    Serial.print(
      gy,
      3
    );


    Serial.println(
      " rad/s"
    );


    Serial.print(
      "GYRO Z: "
    );


    Serial.print(
      gz,
      3
    );


    Serial.println(
      " rad/s"
    );


    Serial.print(
      "Vibration Magnitude: "
    );


    Serial.print(
      vibrationMagnitude,
      3
    );


    Serial.println(
      " m/s²"
    );


    Serial.println();


    Serial.print(
      "Hall Pulses : "
    );


    Serial.println(
      pulses
    );


    Serial.print(
      "RPM         : "
    );


    Serial.println(
      rpm,
      2
    );


    Serial.println(
      "----------------------------------------"
    );
  }


  // =================================================
  // FAULT CHECK
  // =================================================

  const bool highTemperatureNow = temperatureSensorOk && temperature >= temperatureCriticalThreshold;
  const bool highVibrationNow = vibrationMagnitude >= vibrationCriticalThreshold;

  if (highTemperatureNow)
  {
    if (highTemperatureSamples < TEMP_TRIP_CONFIRM_SAMPLES) highTemperatureSamples++;
  }
  else
  {
    highTemperatureSamples = 0;
  }

  if (highVibrationNow)
  {
    if (highVibrationSamples < VIBRATION_TRIP_CONFIRM_SAMPLES) highVibrationSamples++;
  }
  else
  {
    highVibrationSamples = 0;
  }

  bool fault = highTemperatureSamples >= TEMP_TRIP_CONFIRM_SAMPLES ||
               highVibrationSamples >= VIBRATION_TRIP_CONFIRM_SAMPLES;
  String faultReason = "NONE";

  if (highTemperatureSamples >= TEMP_TRIP_CONFIRM_SAMPLES)
  {
    faultReason = "HIGH TEMPERATURE (confirmed)";
  }
  else if (highVibrationSamples >= VIBRATION_TRIP_CONFIRM_SAMPLES)
  {
    faultReason = "HIGH VIBRATION (confirmed)";
  }
  else if (highTemperatureNow)
  {
    faultReason = "HIGH TEMPERATURE (confirming)";
  }
  else if (highVibrationNow)
  {
    faultReason = "HIGH VIBRATION (confirming)";
  }


  // =================================================
  // FLASK REMOTE PUMP COMMAND
  // =================================================

  pollPumpCommand();


  // =================================================
  // OUTPUT CONTROL
  // =================================================

  if (fault)
  {
    digitalWrite(
      GREEN_LED_PIN,
      LOW
    );


    digitalWrite(
      RED_LED_PIN,
      HIGH
    );


    digitalWrite(
      BUZZER_PIN,
      remoteAlarmActive ? HIGH : LOW
    );


    // FAULT = PUMP OFF

    setRelay(
      false
    );
  }
  else
  {
    // Keep existing LED/buzzer behavior

    digitalWrite(
      GREEN_LED_PIN,
      HIGH
    );


    digitalWrite(
      RED_LED_PIN,
      LOW
    );


    digitalWrite(
      BUZZER_PIN,
      remoteAlarmActive ? HIGH : LOW
    );


    // Flask controls relay

    applyRemoteRelayControl(
      false
    );
  }


  // =================================================
  // STATUS
  // =================================================

  if (fault)
  {
    Serial.println();

    Serial.println(
      "STATUS      : FAULT"
    );


    Serial.print(
      "FAULT REASON: "
    );


    Serial.println(
      faultReason
    );


    Serial.println(
      "GREEN LED   : OFF"
    );


    Serial.println(
      "RED LED     : ON"
    );


    Serial.println(
      "BUZZER      : ON"
    );


    Serial.println(
      "RELAY       : OFF"
    );
  }
  else
  {
    Serial.println();

    Serial.println(
      "STATUS      : NORMAL"
    );


    Serial.println(
      "FAULT REASON: NONE"
    );


    Serial.print(
      "GREEN LED   : "
    );


    Serial.println(
      pumpRunning ?
      "ON" :
      "OFF"
    );


    Serial.println(
      "RED LED     : OFF"
    );


    Serial.println(
      "BUZZER      : OFF"
    );


    Serial.print(
      "RELAY       : "
    );


    Serial.println(
      pumpRunning ?
      "ON" :
      "OFF"
    );
  }


  Serial.print(
    "Last Flask Command: "
  );


  Serial.println(
    lastCommand
  );


  Serial.print(
    "Pump Requested: "
  );


  Serial.println(
    pumpRequested ?
    "ON" :
    "OFF"
  );


  Serial.print(
    "Relay GPIO26: "
  );


  Serial.println(
    pumpRunning ?
    "LOW / ON" :
    "HIGH / OFF"
  );


  // =================================================
  // SEND TO FLASK
  // =================================================

  if (
    WiFi.status() ==
    WL_CONNECTED
  )
  {
    HTTPClient http;


    http.setTimeout(
      3000
    );


    http.begin(
      SERVER_URL
    );


    http.addHeader(
      "Content-Type",
      "application/json"
    );


    String json =
      "{";


    json +=
      "\"machine_id\":\"PUMP-001\",";


    json +=
      "\"temperature\":";


    if (temperatureSensorOk)
    {
      json += String(temperature, 2);
    }
    else
    {
      json += "null";
    }


    json +=
      ",";


    json += "\"humidity\":";
    if (humiditySensorOk)
    {
      json += String(humidity, 2);
    }
    else
    {
      json += "null";
    }
    json += ",\"humidity_ok\":";
    json += humiditySensorOk ? "true," : "false,";


    json += "\"current\":";
    if (currentSensorOk)
    {
      json += String(currentAmps, 3);
    }
    else
    {
      json += "null";
    }
    json += ",";
    json += "\"current_ok\":";
    json += currentSensorOk ? "true," : "false,";
    json += "\"temperature_ok\":";
    json += temperatureSensorOk ? "true," : "false,";


    json +=
      "\"acs_adc\":";


    json +=
      String(
        averageADC,
        0
      );


    json +=
      ",";


    json +=
      "\"acs_voltage\":";


    json +=
      String(
        sensorVoltage,
        3
      );


    json +=
      ",";


    json +=
      "\"rpm\":";


    json +=
      String(
        rpm,
        2
      );


    json +=
      ",";


    json +=
      "\"hall_pulses\":";


    json +=
      String(
        pulses
      );


    json +=
      ",";


    json +=
      "\"vibration_x\":";


    json +=
      String(
        ax,
        3
      );


    json +=
      ",";


    json +=
      "\"vibration_y\":";


    json +=
      String(
        ay,
        3
      );


    json +=
      ",";


    json +=
      "\"vibration_z\":";


    json +=
      String(
        az,
        3
      );


    json +=
      ",";


    json +=
      "\"gyro_x\":";


    json +=
      String(
        gx,
        3
      );


    json +=
      ",";


    json +=
      "\"gyro_y\":";


    json +=
      String(
        gy,
        3
      );


    json +=
      ",";


    json +=
      "\"gyro_z\":";


    json +=
      String(
        gz,
        3
      );


    json +=
      ",";


    json +=
      "\"vibration_magnitude\":";


    json +=
      String(
        vibrationMagnitude,
        3
      );


    json +=
      ",";


    json +=
      "\"mpu_ok\":true,";


    json += "\"fault\":";
    json += fault ? "true," : "false,";
    json += "\"fault_reason\":\"";
    json += faultReason;
    json += "\",";


    // New pump state fields

    json +=
      "\"pump_running\":";


    // Report relay output as commanded pump state; RPM is separate telemetry.
    // A zero Hall reading must not make Flask think the relay stopped.
    json += (digitalRead(RELAY_PIN) == RELAY_ON ? "true" : "false");


    json +=
      ",";


    json +=
      "\"relay_state\":";


    json +=
      (
        digitalRead(RELAY_PIN) == RELAY_ON ?
        "true" :
        "false"
      );


    json +=
      ",";


    json +=
      "\"pump_on\":";


    json +=
      (
        digitalRead(RELAY_PIN) == RELAY_ON ?
        "true" :
        "false"
      );


    json +=
      "}";


    Serial.println();

    Serial.println(
      "Sending data to Flask:"
    );


    Serial.println(
      json
    );


    int responseCode =
      http.POST(
        json
      );


    Serial.print(
      "HTTP Response: "
    );


    Serial.println(
      responseCode
    );


    if (
      responseCode > 0
    )
    {
      String response =
        http.getString();


      Serial.print(
        "Flask Response: "
      );


      Serial.println(
        response
      );
    }


    http.end();
  }
  else
  {
    Serial.println(
      "WiFi not connected - data not sent."
    );
  }


  delay(
    1000
  );
}
