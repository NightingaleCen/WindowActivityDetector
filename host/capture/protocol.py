"""Binary streaming protocol parser for firmware/stream_capture.

Packet layout (all integers/floats little-endian):
  Offset  Size  Field
  0       2     magic         0xAA, 0x55
  2       1     pkt_type      0x01=AUDIO, 0x02=IMU, 0x03=INFO, 0x04=START, 0x05=STOP
  3       1     flags         bit 0 = Arduino audio ring overflow
  4       4     seq           uint32 monotonic sequence number
  8       4     timestamp_us  uint32 microseconds since stream start
  12      2     payload_len   uint16 payload size in bytes
  14      N     payload       N bytes
  14+N    2     crc16         CRC-16/CCITT-FALSE over bytes [2 .. 14+N-1]
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import List

MAGIC = b"\xAA\x55"
HEADER_FMT = "<BBIIH"  # pkt_type, flags, seq, timestamp_us, payload_len (12 bytes after magic)
HEADER_SIZE = 2 + struct.calcsize(HEADER_FMT)  # 14 bytes
CRC_SIZE = 2
MAX_PAYLOAD_LEN = 1024

PKT_AUDIO = 0x01
PKT_IMU = 0x02
PKT_INFO = 0x03
PKT_STREAM_START = 0x04
PKT_STREAM_STOP = 0x05

FLAG_AUDIO_OVERFLOW = 0x01

INFO_FMT = "<HHIff"  # protocol_version, board_rev, audio_sample_rate, imu_accel_rate, imu_gyro_rate
STOP_FMT = "<IIII"   # audio_chunks_sent, imu_samples_sent, dropped_audio_chunks, elapsed_us
IMU_FMT = "<6f"      # ax, ay, az, gx, gy, gz

CMD_PING = b"P"
CMD_START = b"S"
CMD_STOP = b"E"


def _build_crc16_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        table.append(crc)
    return tuple(table)


_CRC16_TABLE = _build_crc16_table()


def crc16_ccitt(data: bytes | memoryview) -> int:
    """Compute CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF)."""
    crc = 0xFFFF
    table = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ table[((crc >> 8) ^ b) & 0xFF]
    return crc


def build_packet(
    pkt_type: int,
    payload: bytes = b"",
    *,
    flags: int = 0,
    seq: int = 0,
    timestamp_us: int = 0,
) -> bytes:
    """Build a framed binary packet (useful for testing)."""
    header = struct.pack(HEADER_FMT, pkt_type, flags, seq, timestamp_us, len(payload))
    body = header + payload
    crc = crc16_ccitt(body)
    return MAGIC + body + struct.pack("<H", crc)


@dataclass(slots=True)
class Packet:
    pkt_type: int
    flags: int
    seq: int
    timestamp_us: int
    payload: bytes


@dataclass(slots=True)
class BoardInfo:
    protocol_version: int
    board_rev: int
    audio_sample_rate: int
    imu_accel_rate: float
    imu_gyro_rate: float


@dataclass(slots=True)
class StreamStopStats:
    audio_chunks_sent: int
    imu_samples_sent: int
    dropped_audio_chunks: int
    elapsed_us: int


def decode_board_info(payload: bytes) -> BoardInfo:
    if len(payload) != struct.calcsize(INFO_FMT):
        raise ValueError(f"Unexpected INFO payload size: {len(payload)}")
    proto, rev, audio_rate, accel_rate, gyro_rate = struct.unpack(INFO_FMT, payload)
    return BoardInfo(
        protocol_version=proto,
        board_rev=rev,
        audio_sample_rate=audio_rate,
        imu_accel_rate=accel_rate,
        imu_gyro_rate=gyro_rate,
    )


def decode_stop_stats(payload: bytes) -> StreamStopStats:
    if len(payload) != struct.calcsize(STOP_FMT):
        raise ValueError(f"Unexpected STOP payload size: {len(payload)}")
    audio_chunks, imu_samples, dropped, elapsed_us = struct.unpack(STOP_FMT, payload)
    return StreamStopStats(
        audio_chunks_sent=audio_chunks,
        imu_samples_sent=imu_samples,
        dropped_audio_chunks=dropped,
        elapsed_us=elapsed_us,
    )


def decode_imu(payload: bytes) -> tuple[float, float, float, float, float, float]:
    if len(payload) != struct.calcsize(IMU_FMT):
        raise ValueError(f"Unexpected IMU payload size: {len(payload)}")
    return struct.unpack(IMU_FMT, payload)


class PacketParser:
    """Stateful streaming parser that resynchronizes on corruption."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.crc_errors = 0
        self.resync_bytes = 0

    def reset(self) -> None:
        self._buf.clear()
        self.crc_errors = 0
        self.resync_bytes = 0

    def feed(self, chunk: bytes) -> List[Packet]:
        if chunk:
            self._buf.extend(chunk)

        packets: List[Packet] = []
        buf = self._buf

        while True:
            idx = buf.find(MAGIC)
            if idx == -1:
                if len(buf) > 1:
                    self.resync_bytes += len(buf) - 1
                    del buf[:-1]
                break

            if idx > 0:
                self.resync_bytes += idx
                del buf[:idx]

            if len(buf) < HEADER_SIZE:
                break

            pkt_type, flags, seq, timestamp_us, payload_len = struct.unpack_from(
                HEADER_FMT, buf, 2
            )

            if payload_len > MAX_PAYLOAD_LEN:
                self.resync_bytes += 1
                del buf[:1]
                continue

            total_len = HEADER_SIZE + payload_len + CRC_SIZE
            if len(buf) < total_len:
                break

            body_view = memoryview(buf)[2 : HEADER_SIZE + payload_len]
            expected_crc = struct.unpack_from("<H", buf, HEADER_SIZE + payload_len)[0]
            actual_crc = crc16_ccitt(body_view)
            body_view.release()

            if actual_crc != expected_crc:
                self.crc_errors += 1
                self.resync_bytes += 1
                del buf[:1]
                continue

            payload = bytes(buf[HEADER_SIZE : HEADER_SIZE + payload_len])
            del buf[:total_len]
            packets.append(
                Packet(
                    pkt_type=pkt_type,
                    flags=flags,
                    seq=seq,
                    timestamp_us=timestamp_us,
                    payload=payload,
                )
            )

        return packets
