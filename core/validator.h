#pragma once

#include "bitboards.h"

class MoveValidator {
public:
    static bool is_square_attacked(int sq, bool attacker_is_white, const Pieces& pieces);
    static U64 generate_legal_moves(int sq, int piece_idx, Pieces& pieces, U64 pseudo_moves_bb, int castling_rights, int en_passant_sq = -1);
};
