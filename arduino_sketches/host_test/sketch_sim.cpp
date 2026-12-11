/*
 * sketch_sim.cpp - run the unmodified window_fl.ino on a PC.
 *
 *   ./sketch_sim_a --script cmds.txt [--rec RECORDING_DIR] [--sock PATH]
 *
 * - Serial input comes from a script of "<virtual seconds> <command>" lines.
 * - With --rec, the recording's audio.wav and imu.csv are played into the
 *   PDM / IMU stubs in real (virtual) time, so `infer` runs on real data.
 * - BLE: board B (peripheral) listens on a Unix socket, board A (central)
 *   connects to it. Start B first, then A, with the same --sock path.
 */
#include "Arduino.h"
#include "ArduinoBLE.h"
#include "Arduino_LSM9DS1.h"
#include "PDM.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <deque>

#include "../window_fl/window_fl.ino"

// ------------------------------ virtual clock ------------------------------
static uint64_t g_now_us = 0;
uint32_t micros() { return (uint32_t)(++g_now_us); }
uint32_t millis() { return (uint32_t)(++g_now_us / 1000); }
void delay(uint32_t ms) { g_now_us += (uint64_t)ms * 1000; }
void digitalWrite(int, int) {}

// --------------------------- scripted Serial input -------------------------
SerialStub Serial;
static std::deque<std::pair<double, std::string>> g_script;
static std::string g_line;
static double g_last_cmd_s = 0;

int SerialStub::available()
{
    if (g_line.empty() && !g_script.empty() && g_script.front().first * 1e6 <= (double)g_now_us) {
        g_line = g_script.front().second + "\n";
        g_last_cmd_s = (double)g_now_us / 1e6;
        g_script.pop_front();
    }
    return (int)g_line.size();
}

int SerialStub::read()
{
    if (g_line.empty()) return -1;
    int c = (unsigned char)g_line[0];
    g_line.erase(0, 1);
    return c;
}

// ------------------------------ sensor playback ----------------------------
PDMClass PDM;
IMUClass IMU;
static std::vector<int16_t> g_audio;
static std::vector<double> g_imu_t;
static std::vector<float> g_ax, g_ay, g_az;
static size_t g_audio_pos = 0, g_imu_pos = 0;

int IMUClass::accelerationAvailable()
{
    return g_imu_pos < g_imu_t.size() && g_imu_t[g_imu_pos] * 1e6 <= (double)g_now_us;
}

int IMUClass::readAcceleration(float &x, float &y, float &z)
{
    x = g_ax[g_imu_pos]; y = g_ay[g_imu_pos]; z = g_az[g_imu_pos];
    g_imu_pos++;
    return 1;
}

static void feedAudio()
{
    /* one 256-sample (16 ms) chunk whenever its end time has passed */
    while (g_audio_pos + 256 <= g_audio.size() &&
           (double)(g_audio_pos + 256) / WAD_AUDIO_RATE_HZ * 1e6 <= (double)g_now_us) {
        PDM.deliver(&g_audio[g_audio_pos], 256);
        g_audio_pos += 256;
    }
}

static void loadRecording(const std::string &dir)
{
    FILE *f = fopen((dir + "/audio.wav").c_str(), "rb");
    if (!f) { perror("audio.wav"); exit(1); }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 44, SEEK_SET); /* capture tool writes a plain 44-byte PCM header */
    g_audio.resize((size_t)(size - 44) / 2);
    g_audio.resize(fread(g_audio.data(), 2, g_audio.size(), f));
    fclose(f);

    f = fopen((dir + "/imu.csv").c_str(), "r");
    if (!f) { perror("imu.csv"); exit(1); }
    char line[512];
    fgets(line, sizeof line, f);
    while (fgets(line, sizeof line, f)) {
        double t; long us; float ax, ay, az;
        if (sscanf(line, "%lf,%ld,%f,%f,%f", &t, &us, &ax, &ay, &az) == 5) {
            g_imu_t.push_back(t); g_ax.push_back(ax); g_ay.push_back(ay); g_az.push_back(az);
        }
    }
    fclose(f);
    fprintf(stderr, "[sim] playing %s: %.1f s audio, %zu IMU samples\n", dir.c_str(),
            (double)g_audio.size() / WAD_AUDIO_RATE_HZ, g_imu_t.size());
}

// ------------------------------ BLE transport ------------------------------
BLELocalDevice BLE;
static std::string g_sock = "/tmp/wad_ble_sim.sock";
static int g_listen_fd = -1, g_client_fd = -1;
static std::vector<std::shared_ptr<BLECharImpl>> g_local_chars;

static bool writeAll(int fd, const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    while (n) {
        ssize_t k = write(fd, b, n);
        if (k <= 0) return false;
        b += k; n -= (size_t)k;
    }
    return true;
}

static bool readAll(int fd, void *p, size_t n)
{
    uint8_t *b = (uint8_t *)p;
    while (n) {
        ssize_t k = read(fd, b, n);
        if (k <= 0) return false;
        b += k; n -= (size_t)k;
    }
    return true;
}

/* frame: type, uuid_len, uuid, data_len, data */
static bool sendFrame(int fd, char type, const std::string &uuid, const uint8_t *d, uint8_t n)
{
    uint8_t h[2] = {(uint8_t)type, (uint8_t)uuid.size()};
    return writeAll(fd, h, 2) && writeAll(fd, uuid.data(), uuid.size()) && writeAll(fd, &n, 1) &&
           (n == 0 || writeAll(fd, d, n));
}

static bool recvFrame(int fd, char &type, std::string &uuid, std::vector<uint8_t> &d)
{
    uint8_t h[2], n;
    if (!readAll(fd, h, 2)) return false;
    type = (char)h[0];
    uuid.assign(h[1], '\0');
    if (!readAll(fd, &uuid[0], h[1]) || !readAll(fd, &n, 1)) return false;
    d.resize(n);
    return n == 0 || readAll(fd, d.data(), n);
}

int BLECharacteristic::writeValue(const uint8_t value[], int length, bool)
{
    if (impl_->fd < 0) { /* local characteristic: just update the value */
        impl_->value.assign(value, value + length);
        return 1;
    }
    char t; std::string u; std::vector<uint8_t> d;
    return sendFrame(impl_->fd, 'W', impl_->uuid, value, (uint8_t)length) &&
           recvFrame(impl_->fd, t, u, d) && t == 'A';
}

int BLECharacteristic::read()
{
    if (impl_->fd < 0) return 1;
    char t; std::string u; std::vector<uint8_t> d;
    if (!sendFrame(impl_->fd, 'R', impl_->uuid, nullptr, 0) || !recvFrame(impl_->fd, t, u, d) || t != 'V')
        return 0;
    impl_->value = d;
    return 1;
}

void BLELocalDevice::addService(BLEService &s)
{
    for (auto &c : s.chars_) g_local_chars.push_back(c);
}

int BLELocalDevice::advertise()
{
    if (g_listen_fd >= 0) return 1;
    unlink(g_sock.c_str());
    g_listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a = {};
    a.sun_family = AF_UNIX;
    snprintf(a.sun_path, sizeof a.sun_path, "%s", g_sock.c_str());
    if (bind(g_listen_fd, (sockaddr *)&a, sizeof a) || listen(g_listen_fd, 1)) { perror("bind"); exit(1); }
    fcntl(g_listen_fd, F_SETFL, O_NONBLOCK);
    return 1;
}

void BLELocalDevice::stopAdvertise()
{
    if (g_listen_fd >= 0) { close(g_listen_fd); g_listen_fd = -1; unlink(g_sock.c_str()); }
}

void BLELocalDevice::poll(unsigned long)
{
    if (g_listen_fd >= 0 && g_client_fd < 0) {
        int fd = accept(g_listen_fd, nullptr, nullptr);
        if (fd >= 0) g_client_fd = fd;
    }
    while (g_client_fd >= 0) {
        pollfd p = {g_client_fd, POLLIN, 0};
        if (::poll(&p, 1, 0) <= 0) break;
        char t; std::string u; std::vector<uint8_t> d;
        if (!recvFrame(g_client_fd, t, u, d)) { close(g_client_fd); g_client_fd = -1; break; }
        for (auto &c : g_local_chars) {
            if (c->uuid != u) continue;
            if (t == 'W') {
                c->value = d;
                if (c->handler) c->handler(BLEDevice(g_client_fd), BLECharacteristic(c));
                sendFrame(g_client_fd, 'A', u, nullptr, 0); /* response after the handler */
            } else if (t == 'R') {
                sendFrame(g_client_fd, 'V', u, c->value.data(), (uint8_t)c->value.size());
            }
        }
    }
}

BLEDevice BLELocalDevice::central() { return BLEDevice(g_client_fd); }

BLEDevice BLELocalDevice::available()
{
    delay(10);
    usleep(1000);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a = {};
    a.sun_family = AF_UNIX;
    snprintf(a.sun_path, sizeof a.sun_path, "%s", g_sock.c_str());
    if (connect(fd, (sockaddr *)&a, sizeof a)) { close(fd); return BLEDevice(); }
    return BLEDevice(fd);
}

bool BLEDevice::connected() const
{
    if (fd_ < 0) return false;
    char c;
    ssize_t k = recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return !(k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK));
}

bool BLEDevice::disconnect()
{
    if (fd_ >= 0) close(fd_);
    if (fd_ == g_client_fd) g_client_fd = -1;
    return true;
}

BLECharacteristic BLEDevice::characteristic(const char *uuid) const
{
    auto c = std::make_shared<BLECharImpl>();
    c->uuid = uuid;
    c->fd = fd_;
    return BLECharacteristic(c);
}

// ----------------------------------- main ----------------------------------
int main(int argc, char **argv)
{
    std::string script, rec;
    double max_s = 600;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "--script") script = argv[i + 1];
        else if (k == "--rec") rec = argv[i + 1];
        else if (k == "--sock") g_sock = argv[i + 1];
        else if (k == "--max-s") max_s = atof(argv[i + 1]);
    }
    FILE *f = fopen(script.c_str(), "r");
    if (!f) { fprintf(stderr, "need --script FILE\n"); return 1; }
    char line[256];
    while (fgets(line, sizeof line, f)) {
        double t; char cmd[200];
        if (sscanf(line, "%lf %199[^\n]", &t, cmd) == 2) g_script.push_back({t, cmd});
    }
    fclose(f);
    if (!rec.empty()) loadRecording(rec);

    setup();
    g_now_us = 0;
    for (;;) {
        g_now_us += 50; /* one loop() iteration ~ 50 us */
        feedAudio();
        loop();
        bool idle = g_script.empty() && g_line.empty() && !inferOn && !fedWaiting;
        if (idle && (double)g_now_us / 1e6 > g_last_cmd_s + 0.5) break;
        if ((double)g_now_us / 1e6 > max_s) { printf("[sim] virtual time limit reached\n"); break; }
    }
    return 0;
}
