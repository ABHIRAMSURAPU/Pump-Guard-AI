/*
  StressSense ESP32 BLE sensor example

  Board: ESP32 Dev Module (Arduino IDE)
  Library: ESP32 BLE Arduino (included with Espressif ESP32 board package)

  Wire sensor analog outputs to the ADC pins below and share GND:
    GSR OUT -> GPIO 34 (ADC input only)
    EXG OUT -> GPIO 35 (optional; raw analog signal only)

  IMPORTANT: ESP32 GPIOs are 3.3 V only. Never apply 5 V to an ADC pin.
  Check your sensor module output range and pinout before connecting it.
  Arousal here is a simple illustrative signal, not a validated stress measure.
*/

#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

static const char *DEVICE_NAME = "StressSense_ESP32";
static const char *SERVICE_UUID = "12345678-1234-1234-1234-123456789000";
static const char *DATA_UUID    = "12345678-1234-1234-1234-123456789001";

static constexpr int GSR_PIN = 34;
static constexpr int EXG_PIN = 35;  // Optional raw input; safe to leave unconnected.
static constexpr uint32_t SAMPLE_INTERVAL_MS = 500;

BLECharacteristic *dataCharacteristic = nullptr;
bool clientConnected = false;
uint32_t lastSampleAt = 0;

class ServerCallbacks final : public BLEServerCallbacks {
  void onConnect(BLEServer *) override {
    clientConnected = true;
    Serial.println("BLE client connected");
  }

  void onDisconnect(BLEServer *server) override {
    clientConnected = false;
    Serial.println("BLE client disconnected; advertising again");
    delay(100);
    server->startAdvertising();
  }
};

void setup() {
  Serial.begin(115200);
  delay(300);

  analogReadResolution(12);  // ESP32 ADC values are nominally 0..4095.
  pinMode(GSR_PIN, INPUT);
  pinMode(EXG_PIN, INPUT);

  BLEDevice::init(DEVICE_NAME);
  BLEServer *server = BLEDevice::createServer();
  server->setCallbacks(new ServerCallbacks());

  BLEService *service = server->createService(SERVICE_UUID);
  dataCharacteristic = service->createCharacteristic(
    DATA_UUID,
    BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY
  );
  dataCharacteristic->addDescriptor(new BLE2902());
  dataCharacteristic->setValue("0,0,0");
  service->start();

  BLEAdvertising *advertising = BLEDevice::getAdvertising();
  advertising->addServiceUUID(SERVICE_UUID);
  advertising->setScanResponse(true);
  advertising->start();

  Serial.println("StressSense ESP32 ready");
  Serial.print("Advertising as: "); Serial.println(DEVICE_NAME);
  Serial.print("Service UUID: "); Serial.println(SERVICE_UUID);
  Serial.print("Data UUID: "); Serial.println(DATA_UUID);
  Serial.println("CSV notification format: GSR,EXG,AROUSAL (arousal 0..100)");
}

void loop() {
  const uint32_t now = millis();
  if (now - lastSampleAt < SAMPLE_INTERVAL_MS) {
    delay(5);
    return;
  }
  lastSampleAt = now;

  const int gsr = analogRead(GSR_PIN);
  const int exg = analogRead(EXG_PIN);

  // Placeholder indicator derived from GSR ADC range. Replace with an
  // individually calibrated algorithm only after validating your sensor.
  const int arousal = constrain(map(gsr, 0, 4095, 0, 100), 0, 100);

  char payload[48];
  snprintf(payload, sizeof(payload), "%d,%d,%d", gsr, exg, arousal);
  Serial.println(payload);  // Use Serial Monitor to confirm readings.

  if (clientConnected && dataCharacteristic != nullptr) {
    dataCharacteristic->setValue(reinterpret_cast<uint8_t *>(payload), strlen(payload));
    dataCharacteristic->notify();
  }
}
