/*
 * Hardware Self-Check for Arduino Nano 33 BLE Sense (Rev1 / Rev2)
 *
 * - Scans the internal sensor I2C bus (Wire1) to identify Rev1 vs Rev2
 *   without requiring any third-party IMU library yet.
 * - Verifies the onboard PDM microphone at 16 kHz and prints live peak/RMS
 *   levels every 500 ms.
 * - Uses only the onboard RGB LED (LEDR/LEDG/LEDB) to avoid conflicting with
 *   the TinyML Shield button on D13 (LED_BUILTIN).
 */

#include <Wire.h>
#include <PDM.h>
#include <math.h>

static constexpr int kAudioSampleRate = 16000;
static constexpr size_t kPdmBufferSamples = 256;

static int16_t pdmBuffer[kPdmBufferSamples];

static volatile uint64_t audioSumSq = 0;
static volatile uint32_t audioSampleCount = 0;
static volatile uint32_t audioPeak = 0;
static bool pdmOk = false;

static void setRgb(bool r, bool g, bool b) {
  // Onboard RGB LEDs on Nano 33 BLE Sense are active-LOW.
  digitalWrite(LEDR, r ? LOW : HIGH);
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

static void onPDMdata() {
  int bytesAvailable = PDM.available();
  if (bytesAvailable <= 0) {
    return;
  }
  if (bytesAvailable > static_cast<int>(sizeof(pdmBuffer))) {
    bytesAvailable = static_cast<int>(sizeof(pdmBuffer));
  }

  PDM.read(pdmBuffer, bytesAvailable);
  int samplesRead = bytesAvailable / static_cast<int>(sizeof(int16_t));

  uint64_t localSumSq = 0;
  uint32_t localPeak = 0;
  for (int i = 0; i < samplesRead; ++i) {
    int32_t v = pdmBuffer[i];
    uint32_t av = (v < 0) ? static_cast<uint32_t>(-v) : static_cast<uint32_t>(v);
    localSumSq += static_cast<uint64_t>(av) * static_cast<uint64_t>(av);
    if (av > localPeak) {
      localPeak = av;
    }
  }

  audioSumSq += localSumSq;
  audioSampleCount += static_cast<uint32_t>(samplesRead);
  if (localPeak > audioPeak) {
    audioPeak = localPeak;
  }
}

static const char* identifySensor(uint8_t addr) {
  switch (addr) {
    case 0x6B: return "LSM9DS1 Accel/Gyro (Rev1 IMU)";
    case 0x1E: return "LSM9DS1 Magnetometer (Rev1)";
    case 0x68: return "BMI270 Accel/Gyro (Rev2 IMU)";
    case 0x10: return "BMM150 Magnetometer (Rev2)";
    case 0x5F: return "HTS221 Temp/Humidity (Rev1)";
    case 0x44: return "HS3003 Temp/Humidity (Rev2)";
    case 0x5C: return "LPS22HB Barometer";
    case 0x39: return "APDS9960 Proximity/Gesture/Color";
    default:   return "Unknown I2C device";
  }
}

static void runBoardCheck() {
  Serial.println();
  Serial.println("========================================");
  Serial.println("Arduino Nano 33 BLE Sense Hardware Check");
  Serial.println("========================================");
  Serial.println("Scanning internal sensor bus (Wire1)...");

  bool foundLSM9DS1 = false;
  bool foundBMI270 = false;
  int deviceCount = 0;

  for (uint8_t addr = 0x08; addr <= 0x77; ++addr) {
    Wire1.beginTransmission(addr);
    uint8_t err = Wire1.endTransmission();
    if (err == 0) {
      deviceCount++;
      Serial.print("  Found 0x");
      if (addr < 0x10) {
        Serial.print('0');
      }
      Serial.print(addr, HEX);
      Serial.print(" -> ");
      Serial.println(identifySensor(addr));

      if (addr == 0x6B) foundLSM9DS1 = true;
      if (addr == 0x68) foundBMI270 = true;
    }
  }

  if (deviceCount == 0) {
    Serial.println("  [WARN] No I2C devices found on Wire1.");
  }

  Serial.println();
  if (foundLSM9DS1 && !foundBMI270) {
    Serial.println("==> Detected Board: Nano 33 BLE Sense Rev1");
    Serial.println("==> Recommended IMU library: Arduino_LSM9DS1");
  } else if (foundBMI270 && !foundLSM9DS1) {
    Serial.println("==> Detected Board: Nano 33 BLE Sense Rev2");
    Serial.println("==> Recommended IMU library: Arduino_BMI270_BMM150");
  } else {
    Serial.println("==> Could not uniquely determine Rev1 vs Rev2; inspect addresses above.");
  }

  Serial.print("==> PDM Microphone (16 kHz): ");
  Serial.println(pdmOk ? "OK" : "FAILED");
  Serial.println("----------------------------------------");
  Serial.println("Live mic monitor (clap or tap near board; send any char to re-scan):");
}

void setup() {
  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setRgb(false, false, true);  // Blue: waiting for Serial Monitor

  Serial.begin(115200);
  while (!Serial) {
    delay(10);
  }
  delay(200);

  Wire1.begin();

  PDM.onReceive(onPDMdata);
  pdmOk = PDM.begin(1, kAudioSampleRate);

  if (pdmOk) {
    setRgb(false, true, false);  // Green: ready
  } else {
    setRgb(true, false, false);  // Red: PDM init failed
  }

  runBoardCheck();
}

void loop() {
  if (Serial.available() > 0) {
    while (Serial.available() > 0) {
      Serial.read();
    }
    runBoardCheck();
  }

  static uint32_t lastPrintMs = 0;
  uint32_t nowMs = millis();
  if (pdmOk && (nowMs - lastPrintMs >= 500)) {
    lastPrintMs = nowMs;

    noInterrupts();
    uint64_t sumSq = audioSumSq;
    uint32_t count = audioSampleCount;
    uint32_t peak = audioPeak;
    audioSumSq = 0;
    audioSampleCount = 0;
    audioPeak = 0;
    interrupts();

    float rms = (count > 0) ? sqrtf(static_cast<float>(sumSq) / static_cast<float>(count)) : 0.0f;

    Serial.print("MIC | samples=");
    Serial.print(count);
    Serial.print(" (~");
    Serial.print(count * 2);
    Serial.print(" Hz) | rms=");
    Serial.print(rms, 1);
    Serial.print(" | peak=");
    Serial.println(peak);
  }
}
