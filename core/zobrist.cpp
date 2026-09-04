#include "zobrist.h"
#include <random>

namespace Zobrist {

uint64_t piece_keys[12][64];
uint64_t en_passant_keys[64];
uint64_t castle_keys[16];
uint64_t side_key;

void init() {
    std::mt19937_64 gen(0x123456789ABCDEFULL);
    for(int p = 0; p < 12; ++p) {
        for(int s = 0; s < 64; ++s) {
            piece_keys[p][s] = gen();
        }
    }
    for(int s = 0; s < 64; ++s) {
        en_passant_keys[s] = gen();
    }
    for(int c = 0; c < 16; ++c) {
        castle_keys[c] = gen();
    }
    side_key = gen();
}

uint64_t compute_hash(const Pieces& pieces, int turn, int castling_rights, int en_passant_sq) {
    uint64_t h = 0;
    for(int p = 0; p < 12; ++p) {
        uint64_t bb = pieces.bitboards[p];
        while(bb) {
            int sq = __builtin_ctzll(bb);
            h ^= piece_keys[p][sq];
            bb &= bb - 1;
        }
    }
    if (turn == 1) {
        h ^= side_key;
    }
    h ^= castle_keys[castling_rights & 15];
    if (en_passant_sq != -1) {
        h ^= en_passant_keys[en_passant_sq];
    }
    return h;
}

}
