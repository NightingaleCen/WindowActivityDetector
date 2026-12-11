/* Host stand-in for ArduinoBLE, just enough of the API used by window_fl.ino.
 * Two simulator processes talk over a Unix socket: the peripheral (board B)
 * answers reads/writes only inside BLE.poll(), like the real stack, and the
 * central's writes (with response) and reads block until it does. */
#pragma once
#include <memory>
#include <vector>

#include "Arduino.h"

enum { BLERead = 0x02, BLEWrite = 0x08, BLENotify = 0x10 };
enum BLECharacteristicEvent { BLEWritten = 0 };

class BLEDevice;
class BLECharacteristic;
typedef void (*BLECharacteristicEventHandler)(BLEDevice, BLECharacteristic);

struct BLECharImpl {
    std::string uuid;
    std::vector<uint8_t> value;
    BLECharacteristicEventHandler handler = nullptr;
    int fd = -1; /* >= 0: remote characteristic seen from the central */
};

class BLECharacteristic {
  public:
    BLECharacteristic() {}
    BLECharacteristic(const char *uuid, uint16_t, int valueSize, bool = false)
        : impl_(std::make_shared<BLECharImpl>())
    {
        impl_->uuid = uuid;
        impl_->value.assign((size_t)valueSize, 0);
    }
    explicit BLECharacteristic(std::shared_ptr<BLECharImpl> i) : impl_(std::move(i)) {}
    explicit operator bool() const { return impl_ != nullptr; }
    bool operator!() const { return impl_ == nullptr; }
    int writeValue(const uint8_t value[], int length, bool withResponse = true);
    int read();
    const uint8_t *value() const { return impl_->value.data(); }
    int valueLength() const { return (int)impl_->value.size(); }
    void setEventHandler(BLECharacteristicEvent, BLECharacteristicEventHandler h) { impl_->handler = h; }
    std::shared_ptr<BLECharImpl> impl_;
};

class BLEService {
  public:
    explicit BLEService(const char *uuid) : uuid_(uuid) {}
    void addCharacteristic(BLECharacteristic &c) { chars_.push_back(c.impl_); }
    std::string uuid_;
    std::vector<std::shared_ptr<BLECharImpl>> chars_;
};

class BLEDevice {
  public:
    BLEDevice() {}
    explicit BLEDevice(int fd) : fd_(fd) {}
    explicit operator bool() const { return fd_ >= 0; }
    bool operator!() const { return fd_ < 0; }
    bool connect() { return fd_ >= 0; }
    bool connected() const;
    bool discoverAttributes() { return fd_ >= 0; }
    bool disconnect();
    String address() const { return String("sim:board-B"); }
    BLECharacteristic characteristic(const char *uuid) const;
    int fd_ = -1;
};

class BLELocalDevice {
  public:
    int begin() { return 1; }
    void poll(unsigned long = 0);
    int scanForUuid(const char *, bool = false) { return 1; }
    void stopScan() {}
    BLEDevice available();
    BLEDevice central();
    int advertise();
    void stopAdvertise();
    bool setLocalName(const char *) { return true; }
    bool setAdvertisedService(const BLEService &) { return true; }
    void addService(BLEService &s);
};
extern BLELocalDevice BLE;
