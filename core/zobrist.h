#pragma once
#include <cstdint>
#include "bitboards.h"

namespace Zobrist {
    void init();
    uint64_t compute_hash(const Pieces& pieces, int turn, int castling_rights, int en_passant_sq);
}
