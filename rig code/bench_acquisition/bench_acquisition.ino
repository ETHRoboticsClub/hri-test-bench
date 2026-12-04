/*
  Finger test bench: synchronised force (NAU7802) + Feetech HLS3606M servo acquisition

  - The NAU7802 runs at 80 SPS by default (NAU_SAMPLE_RATE). Its INT pin (data ready) triggers each measurement.
  - On every new force value, the servo is read immediately (position, speed,
    current, temperature): the two measurements are < 1 ms apart.
  - One timestamped CSV line per sample is sent to the PC:
      D,t_us,raw_adc,servo_ok,position,speed,current,temperature
  - Calibration (raw -> grams / newtons) is done on the Python side.

  Board:
    - Uno / Nano: load cell only (no servo), USB at 115200 baud.
    - ESP32 (Serial2) or Mega (Serial1): load cell + servo (a 2nd hardware UART is needed).
  Rate: 80 Hz by default (NAU_SAMPLE_RATE), 320 Hz possible.

  Wiring:
    NAU7802: SDA/SCL on the board's I2C, VCC 3.3V, GND, INT -> NAU_INT_PIN
      ESP32: SDA 21, SCL 22, INT GPIO 4
      Mega : SDA 20, SCL 21, INT pin 2
    Servo (half-duplex bus): through a half-duplex adapter (Feetech URT-1, or
      74HC126 buffer / resistor+diode circuit) connected to SERVO_SERIAL
      ESP32: RX GPIO 16, TX GPIO 17
      Mega : RX1 pin 19, TX1 pin 18
    Common ground between Arduino, NAU7802 and servo power supply!

  Commands from the PC (one letter + Enter):
    s  -> start streaming
    x  -> stop streaming
    m  -> enable/disable servo reading (useful to calibrate the cell alone)
    a  -> re-run the ADC internal calibration (calibrateAFE)
    ?  -> info

  Library: "SparkFun Qwiic Scale NAU7802" (Library Manager)
*/

#include <Wire.h>
#include "SparkFun_Qwiic_Scale_NAU7802_Arduino_Library.h"

#ifndef IRAM_ATTR
#define IRAM_ATTR
#endif

// ================== Sample rate ==================
// NAU7802_SPS_80 : less noise (recommended for precise measurements)
// NAU7802_SPS_320: faster, noisier
#define NAU_SAMPLE_RATE NAU7802_SPS_80

// ================== Board configuration ==================
#if defined(ESP32)
  #define USE_SERVO 1
  #define SERVO_SERIAL Serial2
  const int SERVO_RX_PIN = 16;
  const int SERVO_TX_PIN = 17;
  const int NAU_INT_PIN  = 4;
  const uint32_t PC_BAUD = 921600;
#elif defined(ARDUINO_AVR_MEGA2560)
  #define USE_SERVO 1
  #define SERVO_SERIAL Serial1          // RX1 = 19, TX1 = 18
  const int NAU_INT_PIN  = 2;           // interrupt-capable pin
  const uint32_t PC_BAUD = 1000000;
#else
  // Uno / Nano: no 2nd hardware UART -> load cell only, no servo
  #define USE_SERVO 0
  const int NAU_INT_PIN  = 2;           // Uno: interrupts on pins 2 or 3
  const uint32_t PC_BAUD = 115200;      // enough at 80 Hz
#endif

// ================== Servo configuration ==================
const uint32_t SERVO_BAUD       = 1000000;  // Feetech factory default
const uint8_t  SERVO_ID         = 1;
const uint32_t SERVO_TIMEOUT_US = 1500;

// Block read in a single request: registers 56 to 70
// (check against the memory table of your HLS firmware)
//  56-57 Present Position | 58-59 Present Speed | 60-61 Present Load
//  62 Voltage (0.1 V)     | 63 Temperature (°C) | ... | 69-70 Present Current (6.5 mA/unit)
const uint8_t REG_START = 56;
const uint8_t REG_LEN   = 15;

// ================== Variables ==================
NAU7802 scale;

volatile bool     drdyFlag = false;
volatile uint32_t drdyTime = 0;
volatile uint32_t drdyCount = 0;
bool usePolling = false;     // becomes true if the INT pin doesn't respond

bool streaming    = false;
bool servoEnabled = true;
uint32_t lastSampleUs = 0;

struct ServoData {
  uint16_t position;
  int16_t  speed;
  int16_t  current;
  uint8_t  temperature;
};

// ================== Data-ready interrupt ==================
void IRAM_ATTR onDataReady() {
  drdyTime = micros();
  drdyFlag = true;
  drdyCount++;
}

// ================== Feetech protocol ==================
#if USE_SERVO
int16_t signMag15(uint16_t v) {            // Feetech format: bit 15 = sign
  return (v & 0x8000) ? -(int16_t)(v & 0x7FFF) : (int16_t)v;
}

int readByteUntil(uint32_t deadline) {
  while ((int32_t)(micros() - deadline) < 0) {
    if (SERVO_SERIAL.available()) return SERVO_SERIAL.read();
  }
  return -1;
}

// Reads REG_LEN bytes starting at REG_START. Handles the possible echo of the half-duplex bus.
bool readServoBlock(uint8_t id, uint8_t *buf) {
  uint8_t pkt[8] = {0xFF, 0xFF, id, 4, 0x02, REG_START, REG_LEN, 0};
  uint8_t sum = 0;
  for (int i = 2; i < 7; i++) sum += pkt[i];
  pkt[7] = ~sum;

  while (SERVO_SERIAL.available()) SERVO_SERIAL.read();
  SERVO_SERIAL.write(pkt, 8);
  SERVO_SERIAL.flush();

  uint32_t deadline = micros() + SERVO_TIMEOUT_US;
  while (true) {
    // Look for the FF FF header
    int prev = -1, b;
    while (true) {
      b = readByteUntil(deadline);
      if (b < 0) return false;
      if (prev == 0xFF && b == 0xFF) break;
      prev = b;
    }
    int rid = readByteUntil(deadline);
    if (rid == 0xFF) rid = readByteUntil(deadline);   // FF FF FF header
    int rlen = readByteUntil(deadline);
    if (rid < 0 || rlen < 0) return false;

    // Echo of our own request (LEN = 4) or frame from another servo: skip it
    if (rid != id || rlen != REG_LEN + 2) {
      for (int i = 0; i < rlen; i++)
        if (readByteUntil(deadline) < 0) return false;
      continue;
    }

    int err = readByteUntil(deadline);
    if (err < 0) return false;
    uint8_t s = rid + rlen + err;
    for (int i = 0; i < REG_LEN; i++) {
      b = readByteUntil(deadline);
      if (b < 0) return false;
      buf[i] = (uint8_t)b;
      s += buf[i];
    }
    int chk = readByteUntil(deadline);
    if (chk < 0 || (uint8_t)(~s) != (uint8_t)chk) return false;
    return true;
  }
}

bool readServo(ServoData &d) {
  uint8_t buf[REG_LEN];
  if (!readServoBlock(SERVO_ID, buf)) return false;
  // Low byte first (STS/HLS convention, to be checked)
  d.position    = buf[0] | (buf[1] << 8);                      // reg 56
  d.speed       = signMag15(buf[2] | (buf[3] << 8));           // reg 58
  d.temperature = buf[7];                                      // reg 63
  d.current     = signMag15(buf[13] | (buf[14] << 8));         // reg 69
  return true;
}
#else
bool readServo(ServoData &d) { (void)d; return false; }
#endif

// ================== Utilities ==================
void printInfo() {
  Serial.println(F("I,bench_acquisition v1"));
  Serial.print(F("I,PC_BAUD="));    Serial.println(PC_BAUD);
  Serial.print(F("I,SERVO_ID="));   Serial.println(SERVO_ID);
  Serial.print(F("I,servo_read=")); Serial.println(servoEnabled ? 1 : 0);
  Serial.print(F("I,streaming="));  Serial.println(streaming ? 1 : 0);
  Serial.println(F("I,format=D,t_us,raw,servo_ok,pos,speed,current,temp"));
}

void handleCommand(char c) {
  switch (c) {
    case 's': streaming = true;  Serial.println(F("I,stream_on"));  break;
    case 'x': streaming = false; Serial.println(F("I,stream_off")); break;
    case 'm':
      servoEnabled = USE_SERVO ? !servoEnabled : false;
      Serial.print(F("I,servo_read=")); Serial.println(servoEnabled ? 1 : 0);
      break;
    case 'a':
      scale.calibrateAFE();
      Serial.println(F("I,afe_calibrated"));
      break;
    case '?': printInfo(); break;
    default: break;
  }
}

// ================== Setup ==================
void setup() {
  Serial.begin(PC_BAUD);
  delay(200);

#if USE_SERVO
  #if defined(ESP32)
  SERVO_SERIAL.begin(SERVO_BAUD, SERIAL_8N1, SERVO_RX_PIN, SERVO_TX_PIN);
  #else
  SERVO_SERIAL.begin(SERVO_BAUD);
  #endif
#else
  servoEnabled = false;
#endif

  Wire.begin();
  Wire.setClock(400000);
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(3000, true);   // prevents the I2C bus from hanging forever (loose contact)
#endif

  if (!scale.begin()) {
    Serial.println(F("E,NAU7802 not found"));
    while (1) delay(100);
  }
  scale.setGain(NAU7802_GAIN_128);
  scale.setSampleRate(NAU_SAMPLE_RATE);
  scale.calibrateAFE();   // to redo after changing gain / sample rate

  // Pull-down is not possible on AVR: use a pull-up. If the INT wire is missing, the pin
  // stays high (no spurious edges) and we switch to polling.
  pinMode(NAU_INT_PIN, INPUT_PULLUP);

  // Flush a possibly already-ready conversion to re-arm the INT pin
  if (scale.available()) scale.getReading();
  attachInterrupt(digitalPinToInterrupt(NAU_INT_PIN), onDataReady, RISING);

  // Check that the INT pin responds correctly over 500 ms:
  // ~40 edges expected at 80 Hz. Too few = not connected, far too many = noise.
  uint32_t t0 = millis();
  while (millis() - t0 < 500) {
    if (drdyFlag) { drdyFlag = false; if (scale.available()) scale.getReading(); }
  }
  noInterrupts();
  uint32_t n = drdyCount;
  interrupts();
  if (n < 10 || n > 400) {
    usePolling = true;
    detachInterrupt(digitalPinToInterrupt(NAU_INT_PIN));
    Serial.print(F("I,INT pin incorrect ("));
    Serial.print(n);
    Serial.println(F(" edges in 0.5 s) -> polling mode, check the INT wire"));
  } else {
    Serial.print(F("I,INT pin OK ("));
    Serial.print(n);
    Serial.println(F(" edges in 0.5 s)"));
  }

  printInfo();
  Serial.println(F("I,READY"));
}

// ================== Loop ==================
void loop() {
  while (Serial.available()) handleCommand(Serial.read());

  // Safeguard: if the INT pin starts picking up noise mid-run
  // (> 400 edges/s instead of ~80), switch to polling.
  static uint32_t lastCheckMs = 0, lastCount = 0;
  if (!usePolling && millis() - lastCheckMs >= 1000) {
    noInterrupts();
    uint32_t n = drdyCount;
    interrupts();
    if (n - lastCount > 400) {
      usePolling = true;
      detachInterrupt(digitalPinToInterrupt(NAU_INT_PIN));
      Serial.println(F("I,noise on the INT pin -> polling mode"));
    }
    lastCount = n;
    lastCheckMs = millis();
  }

  bool haveSample = false;
  uint32_t t = 0;

  if (usePolling) {
    if (scale.available()) {          // continuous read of the "data ready" register
      t = micros();
      haveSample = true;
    }
  } else if (drdyFlag) {
    noInterrupts();
    t = drdyTime;
    drdyFlag = false;
    interrupts();
    haveSample = true;
  } else if (micros() - lastSampleUs > 20000 && scale.available()) {
    // Safety: if an edge was missed, the INT pin stays high -> read again
    t = micros();
    haveSample = true;
  }

  if (!haveSample) return;

  int32_t raw = scale.getReading();   // reading -> re-arms the INT pin
  lastSampleUs = t;
  if (!streaming) return;

  ServoData sd = {0, 0, 0, 0};
  bool ok = servoEnabled && readServo(sd);

  char line[80];
  snprintf(line, sizeof(line), "D,%lu,%ld,%d,%u,%d,%d,%u\n",
           (unsigned long)t, (long)raw, ok ? 1 : 0,
           (unsigned)sd.position, (int)sd.speed, (int)sd.current,
           (unsigned)sd.temperature);
  Serial.print(line);
}
