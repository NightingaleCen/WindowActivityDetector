"""Thread-safe serial device manager and streaming recorder for Arduino Nano 33 BLE Sense."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import threading
import time
from typing import Any

import numpy as np
import serial
from serial.tools import list_ports

from host.capture.protocol import (
    BoardInfo,
    CMD_PING,
    CMD_START,
    CMD_STOP,
    FLAG_AUDIO_OVERFLOW,
    PKT_AUDIO,
    PKT_IMU,
    PKT_INFO,
    PKT_STREAM_START,
    PKT_STREAM_STOP,
    PacketParser,
    StreamStopStats,
    decode_board_info,
    decode_imu,
    decode_stop_stats,
)
from host.data.io import save_recording

ARDUINO_VID = 0x2341
BAUD_RATE = 115200


@dataclass(slots=True)
class SerialPortOption:
    device: str
    description: str
    vid: int | None
    pid: int | None
    is_arduino: bool

    @property
    def display_name(self) -> str:
        if self.description and self.description != "n/a":
            return f"{self.device} — {self.description}"
        return self.device


@dataclass(slots=True)
class TakeConfig:
    out_dir: str
    window_id: str
    session_id: str
    description: str = ""
    duration_s: float | None = None
    countdown_s: int = 0


@dataclass(slots=True)
class RecorderSnapshot:
    state: str  # disconnected | idle | countdown | recording | saving
    connected: bool
    port_name: str | None
    board_info: BoardInfo | None
    active_description: str
    countdown_remaining_s: float
    elapsed_s: float
    target_duration_s: float | None
    audio_samples: int
    imu_samples: int
    seq_gaps: int
    crc_errors: int
    overflow_packets: int
    completed_take_seq: int
    last_saved_path: Path | None
    last_error: str | None


def sanitize_slug(text: str, fallback: str = "") -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return slug or fallback


def list_serial_ports() -> list[SerialPortOption]:
    """Return available serial ports with likely Arduino boards sorted first."""
    options: list[SerialPortOption] = []
    for p in list_ports.comports():
        is_arduino = (
            p.vid == ARDUINO_VID
            or "arduino" in (p.description or "").lower()
            or "nano 33 ble" in (p.description or "").lower()
            or "usbmodem" in p.device.lower()
            or "ttyacm" in p.device.lower()
        )
        options.append(
            SerialPortOption(
                device=p.device,
                description=p.description or "",
                vid=p.vid,
                pid=p.pid,
                is_arduino=is_arduino,
            )
        )
    options.sort(key=lambda o: (not (o.vid == ARDUINO_VID), not o.is_arduino, o.device))
    return options


def detect_arduino_port() -> str | None:
    """Return the most likely Arduino serial port device path, or None."""
    options = list_serial_ports()
    for opt in options:
        if opt.vid == ARDUINO_VID:
            return opt.device
    for opt in options:
        if opt.is_arduino:
            return opt.device
    return None


def _handshake(ser: serial.Serial, timeout_s: float = 3.0) -> BoardInfo:
    parser = PacketParser()
    ser.write(CMD_STOP)
    ser.flush()
    time.sleep(0.15)
    ser.reset_input_buffer()

    deadline = time.monotonic() + timeout_s
    last_ping = 0.0
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now - last_ping >= 0.35:
            ser.write(CMD_PING)
            ser.flush()
            last_ping = now

        data = ser.read(max(1, ser.in_waiting))
        for pkt in parser.feed(data):
            if pkt.pkt_type == PKT_INFO:
                return decode_board_info(pkt.payload)

    raise TimeoutError(
        "No handshake response from the Arduino. Please verify:No response from device. Verifystream_capture.ino is uploaded (is LED should be solid blue).uploaded TheandSerial Monitor is closed so the port is not busy. is closed."
    )


class RecorderManager:
    """Thread-safe controller owning the USB serial connection and background recording."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ser: serial.Serial | None = None
        self._port_name: str | None = None
        self._board_info: BoardInfo | None = None

        self._state = "disconnected"
        self._active_description = ""
        self._countdown_end_mono = 0.0
        self._record_start_mono = 0.0
        self._target_duration_s: float | None = None

        self._audio_samples = 0
        self._imu_samples = 0
        self._seq_gaps = 0
        self._crc_errors = 0
        self._overflow_packets = 0

        self._completed_take_seq = 0
        self._last_saved_path: Path | None = None
        self._last_error: str | None = None

        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    def connect(self, port_name: str) -> BoardInfo:
        """Open serial port and handshake with firmware/stream_capture."""
        if not port_name:
            raise ValueError("Please select a serial port first.Select a serial port first.")

        self.disconnect()

        try:
            ser = serial.Serial(port_name, BAUD_RATE, timeout=0.05)
        except serial.SerialException as exc:
            raise RuntimeError(
                f"Could not open serial portFailed to open {port_name}: : {exc}. Close ArduinoSerial Monitor is open, close it and try again.if it is open."
            ) from exc

        try:
            time.sleep(0.25)
            board_info = _handshake(ser)
        except Exception:
            ser.close()
            raise

        with self._lock:
            self._ser = ser
            self._port_name = port_name
            self._board_info = board_info
            self._state = "idle"
            self._last_error = None
        return board_info

    def disconnect(self) -> None:
        """Stop any ongoing take and close the serial port."""
        self.stop_recording(wait=True)
        with self._lock:
            ser = self._ser
            self._ser = None
            self._port_name = None
            self._board_info = None
            self._state = "disconnected"
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

    def start_recording(self, config: TakeConfig) -> None:
        """Start optional countdown and background streaming capture."""
        with self._lock:
            if self._ser is None or self._board_info is None:
                raise RuntimeError("Please connect to theConnect a board first.device first.")
            if self._state in {"countdown", "recording", "saving"}:
                raise RuntimeError("A recording is already in progress. Stop it first.Recording already in progress.")

            self._stop_event.clear()
            self._active_description = config.description.strip()
            self._target_duration_s = config.duration_s
            self._audio_samples = 0
            self._imu_samples = 0
            self._seq_gaps = 0
            self._crc_errors = 0
            self._overflow_packets = 0
            self._last_error = None

            if config.countdown_s > 0:
                self._state = "countdown"
                self._countdown_end_mono = time.monotonic() + float(config.countdown_s)
            else:
                self._state = "recording"
                self._record_start_mono = time.monotonic()

            worker = threading.Thread(
                target=self._recording_worker,
                args=(config,),
                daemon=True,
            )
            self._worker = worker
            worker.start()

    def stop_recording(self, *, wait: bool = True) -> Path | None:
        """Stop an active countdown or recording take."""
        self._stop_event.set()
        with self._lock:
            worker = self._worker
        if wait and worker is not None and worker.is_alive():
            worker.join(timeout=4.0)
        with self._lock:
            return self._last_saved_path

    def get_snapshot(self) -> RecorderSnapshot:
        with self._lock:
            now = time.monotonic()
            countdown_rem = (
                max(0.0, self._countdown_end_mono - now) if self._state == "countdown" else 0.0
            )
            elapsed = (
                max(0.0, now - self._record_start_mono)
                if self._state in {"recording", "saving"}
                else 0.0
            )
            return RecorderSnapshot(
                state=self._state,
                connected=self._ser is not None and self._board_info is not None,
                port_name=self._port_name,
                board_info=self._board_info,
                active_description=self._active_description,
                countdown_remaining_s=countdown_rem,
                elapsed_s=elapsed,
                target_duration_s=self._target_duration_s,
                audio_samples=self._audio_samples,
                imu_samples=self._imu_samples,
                seq_gaps=self._seq_gaps,
                crc_errors=self._crc_errors,
                overflow_packets=self._overflow_packets,
                completed_take_seq=self._completed_take_seq,
                last_saved_path=self._last_saved_path,
                last_error=self._last_error,
            )

    def _recording_worker(self, config: TakeConfig) -> None:
        with self._lock:
            ser = self._ser
            board_info = self._board_info
            port_name = self._port_name or ""

        if ser is None or board_info is None:
            with self._lock:
                self._state = "disconnected"
            return

        if config.countdown_s > 0:
            while not self._stop_event.is_set():
                with self._lock:
                    remaining = self._countdown_end_mono - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.05, remaining))

            if self._stop_event.is_set():
                with self._lock:
                    self._state = "idle"
                return

        parser = PacketParser()
        audio_bytes_list: list[bytes] = []
        audio_chunk_rows: list[tuple[int, int, int]] = []
        imu_rows: list[tuple[int, float, float, float, float, float, float]] = []

        start_info: BoardInfo | None = None
        stop_stats: StreamStopStats | None = None
        expected_seq: int | None = None
        seq_gaps = 0
        overflow_packets = 0
        audio_sample_count = 0

        started_utc = datetime.now(timezone.utc)
        started_local = datetime.now()
        stop_sent = False
        stop_deadline: float | None = None

        try:
            ser.reset_input_buffer()
            host_start_mono = time.monotonic()
            with self._lock:
                self._state = "recording"
                self._record_start_mono = host_start_mono

            ser.write(CMD_START)
            ser.flush()

            while True:
                now = time.monotonic()
                duration_reached = (
                    config.duration_s is not None
                    and (now - host_start_mono) >= config.duration_s
                )
                if not stop_sent and (self._stop_event.is_set() or duration_reached):
                    stop_sent = True
                    host_stop_mono = now
                    with self._lock:
                        self._state = "saving"
                    ser.write(CMD_STOP)
                    ser.flush()
                    stop_deadline = now + 1.5

                if stop_deadline is not None and now >= stop_deadline:
                    break

                chunk = ser.read(max(1, min(4096, ser.in_waiting or 1)))
                if not chunk:
                    continue

                got_stop = False
                for pkt in parser.feed(chunk):
                    if pkt.pkt_type == PKT_STREAM_START:
                        start_info = decode_board_info(pkt.payload)
                        expected_seq = 0
                    elif pkt.pkt_type == PKT_AUDIO:
                        if expected_seq is not None and pkt.seq != expected_seq:
                            seq_gaps += (pkt.seq - expected_seq) if pkt.seq > expected_seq else 1
                        expected_seq = pkt.seq + 1
                        if pkt.flags & FLAG_AUDIO_OVERFLOW:
                            overflow_packets += 1
                        num_samples = len(pkt.payload) // 2
                        chunk_idx = len(audio_chunk_rows)
                        audio_bytes_list.append(pkt.payload)
                        audio_chunk_rows.append((chunk_idx, pkt.timestamp_us, num_samples))
                        audio_sample_count += num_samples
                    elif pkt.pkt_type == PKT_IMU:
                        if expected_seq is not None and pkt.seq != expected_seq:
                            seq_gaps += (pkt.seq - expected_seq) if pkt.seq > expected_seq else 1
                        expected_seq = pkt.seq + 1
                        ax, ay, az, gx, gy, gz = decode_imu(pkt.payload)
                        imu_rows.append((pkt.timestamp_us, ax, ay, az, gx, gy, gz))
                    elif pkt.pkt_type == PKT_STREAM_STOP:
                        stop_stats = decode_stop_stats(pkt.payload)
                        got_stop = True
                        break

                with self._lock:
                    self._audio_samples = audio_sample_count
                    self._imu_samples = len(imu_rows)
                    self._seq_gaps = seq_gaps
                    self._crc_errors = parser.crc_errors
                    self._overflow_packets = overflow_packets

                if got_stop:
                    break

            if not stop_sent:
                host_stop_mono = time.monotonic()

            audio = (
                np.frombuffer(b"".join(audio_bytes_list), dtype="<i2").copy()
                if audio_bytes_list
                else np.empty(0, dtype="<i2")
            )
            audio_rate = (
                start_info.audio_sample_rate
                if start_info is not None
                else board_info.audio_sample_rate
            )
            host_duration_s = max(0.0, host_stop_mono - host_start_mono)
            board_duration_s = (
                stop_stats.elapsed_us / 1e6 if stop_stats is not None else host_duration_s
            )
            audio_duration_s = len(audio) / float(audio_rate) if audio_rate > 0 else 0.0
            eff_audio_hz = len(audio) / board_duration_s if board_duration_s > 0 else 0.0
            eff_imu_hz = len(imu_rows) / board_duration_s if board_duration_s > 0 else 0.0
            board_dropped_audio = (
                stop_stats.dropped_audio_chunks if stop_stats is not None else -1
            )

            out_root = Path(config.out_dir.strip() or "data/pilot")
            win_slug = sanitize_slug(config.window_id, "win1")
            sess_slug = sanitize_slug(config.session_id, "s01")
            desc_slug = sanitize_slug(config.description, "")
            parts = [started_local.strftime("%Y%m%d_%H%M%S"), win_slug, sess_slug]
            if desc_slug:
                parts.append(desc_slug[:40])
            folder_name = "_".join(parts)

            rec_dir = out_root / folder_name
            suffix = 1
            while rec_dir.exists():
                rec_dir = out_root / f"{folder_name}_{suffix}"
                suffix += 1

            meta: dict[str, Any] = {
                "recording_id": rec_dir.name,
                "created_at_utc": started_utc.isoformat(),
                "created_at_local": started_local.isoformat(timespec="seconds"),
                "window_id": config.window_id.strip() or "win1",
                "session_id": config.session_id.strip() or "s01",
                "description": config.description.strip(),
                "port": port_name,
                "board": {
                    "protocol_version": board_info.protocol_version,
                    "board_rev": board_info.board_rev,
                    "audio_sample_rate_hz": audio_rate,
                    "imu_accel_rate_hz": board_info.imu_accel_rate,
                    "imu_gyro_rate_hz": board_info.imu_gyro_rate,
                },
                "duration": {
                    "host_s": round(host_duration_s, 4),
                    "board_s": round(board_duration_s, 4),
                    "audio_s": round(audio_duration_s, 4),
                },
                "counts": {
                    "audio_samples": int(len(audio)),
                    "audio_chunks": int(len(audio_chunk_rows)),
                    "imu_samples": int(len(imu_rows)),
                    "effective_audio_hz": round(eff_audio_hz, 2),
                    "effective_imu_hz": round(eff_imu_hz, 2),
                },
                "integrity": {
                    "received_stop_ack": stop_stats is not None,
                    "seq_gaps": int(seq_gaps),
                    "crc_errors": int(parser.crc_errors),
                    "resync_bytes": int(parser.resync_bytes),
                    "board_dropped_audio_chunks": int(board_dropped_audio),
                    "overflow_flagged_packets": int(overflow_packets),
                    "board_audio_chunks_sent": (
                        int(stop_stats.audio_chunks_sent) if stop_stats else None
                    ),
                    "board_imu_samples_sent": (
                        int(stop_stats.imu_samples_sent) if stop_stats else None
                    ),
                },
            }

            saved_path = save_recording(
                rec_dir,
                audio_samples=audio,
                audio_sample_rate=audio_rate,
                imu_rows=imu_rows,
                audio_chunk_rows=audio_chunk_rows,
                meta=meta,
            )

            with self._lock:
                self._last_saved_path = saved_path
                self._completed_take_seq += 1
                self._state = "idle"
                self._last_error = None
        except Exception as exc:
            with self._lock:
                self._last_error = f"Recording interrupted or serial read failed: Capture error: {exc}"
                self._state = "idle" if self._ser is not None else "disconnected"
