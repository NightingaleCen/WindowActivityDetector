/* Minimal host-side stand-in for the Arduino core, used only to compile and
 * run window_fl.ino on a PC (see host_test/sketch_sim.cpp). Time is virtual. */
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <string>

#define LEDR 22
#define LEDG 23
#define LEDB 24
#define LOW 0
#define HIGH 1
#define OUTPUT 1

uint32_t millis();
uint32_t micros();
void delay(uint32_t ms);
inline void pinMode(int, int) {}
void digitalWrite(int pin, int v);
inline void noInterrupts() {}
inline void interrupts() {}

class String {
    std::string s_;
  public:
    String(const char *c = "") : s_(c) {}
    const char *c_str() const { return s_.c_str(); }
};

class SerialStub {
  public:
    void begin(long) {}
    explicit operator bool() const { return true; }
    int available();
    int read();
    void print(const char *s) { fputs(s, stdout); }
    void print(const String &s) { fputs(s.c_str(), stdout); }
    void print(char c) { putchar(c); }
    void print(int v) { printf("%d", v); }
    void print(unsigned int v) { printf("%u", v); }
    void print(long v) { printf("%ld", v); }
    void print(unsigned long v) { printf("%lu", v); }
    void print(double v, int digits = 2) { printf("%.*f", digits, v); }
    template <typename T> void println(T v) { print(v); putchar('\n'); fflush(stdout); }
    void println(double v, int digits) { print(v, digits); putchar('\n'); fflush(stdout); }
    void println() { putchar('\n'); fflush(stdout); }
};
extern SerialStub Serial;
