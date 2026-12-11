/* Host stand-in for the PDM library: audio comes from a WAV file, delivered by
 * sketch_sim.cpp in 256-sample chunks on the virtual clock. */
#pragma once
#include "Arduino.h"

class PDMClass {
  public:
    void onReceive(void (*cb)()) { cb_ = cb; }
    int begin(int, long) { return 1; }
    int available() { return pending_bytes_; }
    int read(void *dst, int bytes)
    {
        if (bytes > pending_bytes_) bytes = pending_bytes_;
        memcpy(dst, pending_, (size_t)bytes);
        pending_ += bytes / 2;
        pending_bytes_ -= bytes;
        return bytes;
    }
    /* simulator side: hand one chunk to the sketch's callback */
    void deliver(const int16_t *samples, int n)
    {
        pending_ = samples;
        pending_bytes_ = n * 2;
        if (cb_) cb_();
        pending_bytes_ = 0;
    }

  private:
    void (*cb_)() = nullptr;
    const int16_t *pending_ = nullptr;
    int pending_bytes_ = 0;
};
extern PDMClass PDM;
