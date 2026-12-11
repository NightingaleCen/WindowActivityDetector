/* Host stand-in for the IMU library: samples come from imu.csv (sketch_sim.cpp). */
#pragma once
#include "Arduino.h"

class IMUClass {
  public:
    int begin() { return 1; }
    int accelerationAvailable();
    int readAcceleration(float &x, float &y, float &z);
};
extern IMUClass IMU;
