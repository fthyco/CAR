#pragma once

#include "bitboards.h"
#include <vector>

namespace Lookups {
    extern const std::vector<int> ROOK_OFFSETS;
    extern const std::vector<int> BISHOP_OFFSETS;
    extern const std::vector<int> QUEEN_OFFSETS;

    extern U64 KNIGHT_ATTACKS[64];
    extern U64 KING_ATTACKS[64];

    void precompute_attacks();

    U64 get_sliding_moves(int sq, const std::vector<int>& offsets, U64 friendly_mask, U64 enemy_mask);
    U64 get_piece_moves(int sq, int piece_idx, U64 friendly_mask, U64 enemy_mask, U64 occupied, int en_passant_sq = -1);
}
