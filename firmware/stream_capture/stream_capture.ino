/*
 * USB Binary Streaming Capture Firmware for Arduino Nano 33 BLE Sense
 *
 * Streams synchronized 16 kHz 16-bit PCM audio (from onboard PDM mic) and
 * ~119 Hz 6-axis IMU readings (accel in g, gyro in deg/s) over USB CDC using
 * framed binary packets with sequence numbers, microsecond timestamps, and
 * CRC-16/CCITT-FALSE checksums.
 *
 * Required library:
 *   - Rev1 (default): Arduino_LSM9DS1
 *   - Rev2:           Arduino_BMI270_BMM150 (set BOARD_REV to 2 below)
 *
 * Note: Uses only the onboard RGB LED (LEDR/LEDG/LEDB) so it never conflicts
 * with the TinyML Shield push button on D13 (LED_BUILTIN).
 */

#define BOARD_REV 1

#if BOARD_REV == 1
#include <Arduino_LSM9DS1.h>
#elif BOARD_REV == 2
#include <Arduino_BMI270_BMM150.h>
#else
#error "BOARD_REV must be 1 or 2"
#endif

#include <PDM.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

static constexpr uint16_t kProtocolVersion = 1;
static constexpr uint32_t kAudioSampleRate = 16000;
static constexpr size_t kPdmChunkSamples = 256;       // 16 ms @ 16 kHz = 512 B
static constexpr uint32_t kAudioRingSlots = 32;       // Must be power of 2 (~512 ms buffer, ~16 KB RAM)
static constexpr uint32_t kAudioRingMask = kAudioRingSlots - 1;

static constexpr uint8_t kMagic0 = 0xAA;
static constexpr uint8_t kMagic1 = 0x55;

static constexpr uint8_t kPktAudio = 0x01;
static constexpr uint8_t kPktImu = 0x02;
static constexpr uint8_t kPktInfo = 0x03;
static constexpr uint8_t kPktStreamStart = 0x04;
static constexpr uint8_t kPktStreamStop = 0x05;

static constexpr uint8_t kFlagAudioOverflow = 0x01;

static constexpr size_t kHeaderSize = 14;
static constexpr size_t kCrcSize = 2;
static constexpr size_t kMaxPayloadBytes = kPdmChunkSamples * sizeof(int16_t);

// ---------------------------------------------------------------------------
// Audio Ring Buffer (Single-Producer ISR/Callback -> Single-Consumer loop)
// ---------------------------------------------------------------------------

struct AudioSlot {
  uint32_t timestampUs;
  uint16_t numSamples;
  int16_t samples[kPdmChunkSamples];
};

static AudioSlot audioRing[kAudioRingSlots];
static int16_t discardBuffer[kPdmChunkSamples];

static volatile uint32_t audioRingWrite = 0;
static volatile uint32_t audioRingRead = 0;
static volatile uint32_t droppedAudioChunks = 0;
static volatile bool overflowFlagPending = false;

static volatile bool streaming = false;
static volatile uint32_t streamStartUs = 0;

// ---------------------------------------------------------------------------
// Runtime State & TX Buffer
// ---------------------------------------------------------------------------

static uint8_t txBuffer[kHeaderSize + kMaxPayloadBytes + kCrcSize];
static uint32_t streamSeq = 0;
static uint32_t audioChunksSent = 0;
static uint32_t imuSamplesSent = 0;

static float imuAccelRate = 0.0f;
static float imuGyroRate = 0.0f;
static bool sensorsOk = false;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static void setRgb(bool r, bool g, bool b) {
  // Onboard RGB LEDs on Nano 33 BLE Sense are active-LOW.
  digitalWrite(LEDR, r ? LOW : HIGH);
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

static inline void putU16LE(uint8_t* dst, uint16_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFF);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

static inline void putU32LE(uint8_t* dst, uint32_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFF);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

static inline void putF32LE(uint8_t* dst, float v) {
  uint32_t bits = 0;
  memcpy(&bits, &v, sizeof(bits));
  putU32LE(dst, bits);
}

static uint16_t crc16Ccitt(const uint8_t* data, size_t len) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < len; ++i) {
    crc ^= static_cast<uint16_t>(data[i]) << 8;
    for (int bit = 0; bit < 8; ++bit) {
      if (crc & 0x8000) {
        crc = static_cast<uint16_t>((crc << 1) ^ 0x1021);
      } else {
        crc = static_cast<uint16_t>(crc << 1);
      }
    }
  }
  return crc;
}

static void sendPacket(uint8_t pktType, uint8_t flags, uint32_t seq,
                       uint32_t timestampUs, const uint8_t* payload,
                       uint16_t payloadLen) {
  if (payloadLen > kMaxPayloadBytes) {
    return;
  }

  txBuffer[0] = kMagic0;
  txBuffer[1] = kMagic1;
  txBuffer[2] = pktType;
  txBuffer[3] = flags;
  putU32LE(&txBuffer[4], seq);
  putU32LE(&txBuffer[8], timestampUs);
  putU16LE(&txBuffer[12], payloadLen);

  if (payloadLen > 0 && payload != nullptr) {
    memcpy(&txBuffer[kHeaderSize], payload, payloadLen);
  }

  uint16_t crc = crc16Ccitt(&txBuffer[2], (kHeaderSize - 2) + payloadLen);
  putU16LE(&txBuffer[kHeaderSize + payloadLen], crc);

  size_t totalLen = kHeaderSize + payloadLen + kCrcSize;
  Serial.write(txBuffer, totalLen);
}

static void sendInfoPacket(uint8_t pktType) {
  uint8_t payload[16];
  putU16LE(&payload[0], kProtocolVersion);
  putU16LE(&payload[2], static_cast<uint16_t>(BOARD_REV));
  putU32LE(&payload[4], kAudioSampleRate);
  putF32LE(&payload[8], imuAccelRate);
  putF32LE(&payload[12], imuGyroRate);
  sendPacket(pktType, 0, 0, 0, payload, sizeof(payload));
}

static void sendStopPacket(uint32_t elapsedUs) {
  noInterrupts();
  uint32_t dropped = droppedAudioChunks;
  interrupts();

  uint8_t payload[16];
  putU32LE(&payload[0], audioChunksSent);
  putU32LE(&payload[4], imuSamplesSent);
  putU32LE(&payload[8], dropped);
  putU32LE(&payload[12], elapsedUs);

  uint8_t flags = (dropped > 0) ? kFlagAudioOverflow : 0;
  sendPacket(kPktStreamStop, flags, streamSeq, elapsedUs, payload, sizeof(payload));
}

// ---------------------------------------------------------------------------
// PDM Callback (keeps running continuously so the mic stays settled)
// ---------------------------------------------------------------------------

static void onPDMdata() {
  while (true) {
    int bytesAvailable = PDM.available();
    if (bytesAvailable < static_cast<int>(sizeof(int16_t))) {
      break;
    }

    int bytesToRead = bytesAvailable;
    if (bytesToRead > static_cast<int>(kMaxPayloadBytes)) {
      bytesToRead = static_cast<int>(kMaxPayloadBytes);
    }
    bytesToRead &= ~1;  // Keep aligned to 16-bit samples

    if (!streaming) {
      PDM.read(discardBuffer, bytesToRead);
      continue;
    }

    uint32_t writeIdx = audioRingWrite;
    uint32_t readIdx = audioRingRead;
    if ((writeIdx - readIdx) >= kAudioRingSlots) {
      PDM.read(discardBuffer, bytesToRead);
      droppedAudioChunks++;
      overflowFlagPending = true;
      continue;
    }

    AudioSlot& slot = audioRing[writeIdx & kAudioRingMask];
    int bytesRead = PDM.read(slot.samples, bytesToRead);
    if (bytesRead <= 0) {
      break;
    }

    slot.timestampUs = micros() - streamStartUs;
    slot.numSamples = static_cast<uint16_t>(bytesRead / static_cast<int>(sizeof(int16_t)));
    audioRingWrite = writeIdx + 1;
  }
}

// ---------------------------------------------------------------------------
// Stream Lifecycle
// ---------------------------------------------------------------------------

static void flushQueuedAudio() {
  while (true) {
    noInterrupts();
    uint32_t readIdx = audioRingRead;
    uint32_t writeIdx = audioRingWrite;
    bool overflow = overflowFlagPending;
    overflowFlagPending = false;
    interrupts();

    if (readIdx == writeIdx) {
      break;
    }

    const AudioSlot& slot = audioRing[readIdx & kAudioRingMask];
    uint16_t payloadLen = static_cast<uint16_t>(slot.numSamples * sizeof(int16_t));
    uint8_t flags = overflow ? kFlagAudioOverflow : 0;

    sendPacket(kPktAudio, flags, streamSeq++, slot.timestampUs,
               reinterpret_cast<const uint8_t*>(slot.samples), payloadLen);
    audioChunksSent++;

    noInterrupts();
    audioRingRead = readIdx + 1;
    interrupts();

    if (overflow) {
      setRgb(true, true, false);  // Yellow: overflow warning
    }
  }
}

static void startStream() {
  if (!sensorsOk) {
    return;
  }

  // Drain any stale IMU sample before starting
  float dummyX, dummyY, dummyZ;
  if (IMU.accelerationAvailable()) {
    IMU.readAcceleration(dummyX, dummyY, dummyZ);
  }
  if (IMU.gyroscopeAvailable()) {
    IMU.readGyroscope(dummyX, dummyY, dummyZ);
  }

  noInterrupts();
  streaming = false;
  audioRingRead = 0;
  audioRingWrite = 0;
  droppedAudioChunks = 0;
  overflowFlagPending = false;
  streamStartUs = micros();
  interrupts();

  streamSeq = 0;
  audioChunksSent = 0;
  imuSamplesSent = 0;

  sendInfoPacket(kPktStreamStart);

  noInterrupts();
  streaming = true;
  interrupts();

  setRgb(false, true, false);  // Green: streaming
}

static void stopStream() {
  if (!streaming) {
    // Still reply with a stop packet so host handshakes cleanly.
    sendStopPacket(0);
    setRgb(false, false, true);
    return;
  }

  noInterrupts();
  streaming = false;
  uint32_t elapsedUs = micros() - streamStartUs;
  interrupts();

  flushQueuedAudio();
  sendStopPacket(elapsedUs);
  setRgb(false, false, true);  // Blue: idle
}

static void handleCommands() {
  while (Serial.available() > 0) {
    int c = Serial.read();
    if (c == 'P' || c == 'p') {
      sendInfoPacket(kPktInfo);
    } else if (c == 'S' || c == 's') {
      startStream();
    } else if (c == 'E' || c == 'e') {
      stopStream();
    }
  }
}

// ---------------------------------------------------------------------------
// Arduino Entry Points
// ---------------------------------------------------------------------------

void setup() {
  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setRgb(true, false, true);  // Magenta: initializing

  Serial.begin(115200);

  bool imuOk = IMU.begin();
  if (imuOk) {
    imuAccelRate = IMU.accelerationSampleRate();
    imuGyroRate = IMU.gyroscopeSampleRate();
  }

  PDM.onReceive(onPDMdata);
  bool pdmOk = PDM.begin(1, kAudioSampleRate);

  sensorsOk = imuOk && pdmOk;
  if (sensorsOk) {
    setRgb(false, false, true);  // Blue: idle and ready
  } else {
    setRgb(true, false, false);  // Red: sensor initialization error
  }
}

void loop() {
  if (!sensorsOk) {
    delay(100);
    return;
  }

  if (streaming && !Serial) {
    noInterrupts();
    streaming = false;
    interrupts();
    setRgb(false, false, true);
    return;
  }

  handleCommands();

  if (!streaming) {
    delay(1);
    return;
  }

  // 1. Poll IMU (6-DOF synchronized sample)
  if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
    float ax, ay, az, gx, gy, gz;
    IMU.readAcceleration(ax, ay, az);
    IMU.readGyroscope(gx, gy, gz);
    uint32_t ts = micros() - streamStartUs;

    uint8_t payload[24];
    putF32LE(&payload[0], ax);
    putF32LE(&payload[4], ay);
    putF32LE(&payload[8], az);
    putF32LE(&payload[12], gx);
    putF32LE(&payload[16], gy);
    putF32LE(&payload[20], gz);

    sendPacket(kPktImu, 0, streamSeq++, ts, payload, sizeof(payload));
    imuSamplesSent++;
  }

  // 2. Drain one queued audio chunk per iteration so IMU is never starved
  noInterrupts();
  uint32_t readIdx = audioRingRead;
  uint32_t writeIdx = audioRingWrite;
  bool overflow = overflowFlagPending;
  overflowFlagPending = false;
  interrupts();

  if (readIdx != writeIdx) {
    const AudioSlot& slot = audioRing[readIdx & kAudioRingMask];
    uint16_t payloadLen = static_cast<uint16_t>(slot.numSamples * sizeof(int16_t));
    uint8_t flags = overflow ? kFlagAudioOverflow : 0;

    sendPacket(kPktAudio, flags, streamSeq++, slot.timestampUs,
               reinterpret_cast<const uint8_t*>(slot.samples), payloadLen);
    audioChunksSent++;

    noInterrupts();
    audioRingRead = readIdx + 1;
    interrupts();

    if (overflow) {
      setRgb(true, true, false);  // Yellow: overflow warning
    }
  }
}
