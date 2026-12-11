/*
 * ble_protocol.h - Wire format for federated averaging between two boards.
 *
 * Board B (peripheral) exposes one GATT service with two 20-byte
 * characteristics. Board A (central, also the aggregator) drives everything:
 *
 *   a2b  (A writes, with response)  : commands + chunks of the global model
 *   b2a  (A reads)                  : B's state, or the chunk A asked for
 *
 * 20-byte messages fit the default BLE MTU (23 bytes) so no MTU negotiation
 * is needed. One model (68 floats + sample count = 276 bytes) is 18 chunks.
 *
 * One FedAvg round r:
 *   A -> B  TRAIN(r, epochs)             both boards train locally
 *   A <- B  STATE(r, trained)            A polls b2a until B is done
 *   A -> B  GET(i), A <- B CHUNK(i)      A pulls B's local model + n_B
 *   A       global = (n_A*w_A + n_B*w_B) / (n_A + n_B)
 *   A -> B  SET(i) ... COMMIT(r)         B adopts the global model
 * Round 0 is just SET ... COMMIT(0), so both boards start from A's weights.
 */
#ifndef WAD_BLE_PROTOCOL_H
#define WAD_BLE_PROTOCOL_H

#include <stdint.h>
#include "train.h"

#define WAD_BLE_NAME "WAD-B"
#define WAD_SVC_UUID "7a1e0000-5c2b-4c1e-9b7a-3f2d1c0b0a01"
#define WAD_A2B_UUID "7a1e0001-5c2b-4c1e-9b7a-3f2d1c0b0a01"
#define WAD_B2A_UUID "7a1e0002-5c2b-4c1e-9b7a-3f2d1c0b0a01"

enum : uint8_t {
    OP_SET = 0x01,    /* idx, 16 bytes of the global model     */
    OP_COMMIT = 0x02, /* round: adopt the received global model */
    OP_TRAIN = 0x03,  /* round, arg = local epochs              */
    OP_GET = 0x04,    /* idx: put that chunk of B's model on b2a */
    OP_DONE = 0x05,   /* federated session finished             */
    OP_STATE = 0x81,  /* round, arg = STATE_*                   */
    OP_CHUNK = 0x82,  /* idx, 16 bytes of B's local model       */
};

enum : uint8_t { STATE_IDLE = 0, STATE_TRAINING = 1, STATE_TRAINED = 2, STATE_COMMITTED = 3 };

#define WAD_CHUNK_DATA 16

struct __attribute__((packed)) WadMsg {
    uint8_t op, round, idx, arg;
    uint8_t data[WAD_CHUNK_DATA];
};
static_assert(sizeof(WadMsg) == 20, "WadMsg must fit the default BLE MTU");

/* What gets exchanged each round: weights + number of local training windows. */
struct WadPayload {
    wad_params_t params;
    uint32_t n_train;
};
static_assert(sizeof(WadPayload) == sizeof(wad_params_t) + 4, "unexpected padding in WadPayload");

#define WAD_NUM_CHUNKS ((int)((sizeof(WadPayload) + WAD_CHUNK_DATA - 1) / WAD_CHUNK_DATA))
#define WAD_PAYLOAD_BUF (WAD_NUM_CHUNKS * WAD_CHUNK_DATA)

#endif /* WAD_BLE_PROTOCOL_H */
