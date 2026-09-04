#include "lookups.h"
#include "board.h"
#include <cstdlib>

namespace Lookups {

    const std::vector<int> ROOK_OFFSETS = {8, -8, 1, -1};
    const std::vector<int> BISHOP_OFFSETS = {9, 7, -7, -9};
    const std::vector<int> QUEEN_OFFSETS = {8, -8, 1, -1, 9, 7, -7, -9};

    U64 KNIGHT_ATTACKS[64] = {0};
    U64 KING_ATTACKS[64] = {0};

    void precompute_attacks() {
        for (int sq = 0; sq < 64; ++sq) {
            U64 attacks = 0;
            U64 knight = 1ULL << sq;

            if (sq + 17 < 64) attacks |= (knight << 17) & BoardConstants::NOT_FILE_A;
            if (sq + 15 < 64) attacks |= (knight << 15) & BoardConstants::NOT_FILE_H;
            if (sq + 10 < 64) attacks |= (knight << 10) & BoardConstants::NOT_FILE_A & BoardConstants::NOT_FILE_B;
            if (sq + 6 < 64)  attacks |= (knight << 6)  & BoardConstants::NOT_FILE_G & BoardConstants::NOT_FILE_H;

            if (sq - 15 >= 0) attacks |= (knight >> 15) & BoardConstants::NOT_FILE_A;
            if (sq - 17 >= 0) attacks |= (knight >> 17) & BoardConstants::NOT_FILE_H;
            if (sq - 6 >= 0)  attacks |= (knight >> 6)  & BoardConstants::NOT_FILE_A & BoardConstants::NOT_FILE_B;
            if (sq - 10 >= 0) attacks |= (knight >> 10) & BoardConstants::NOT_FILE_G & BoardConstants::NOT_FILE_H;

            KNIGHT_ATTACKS[sq] = attacks;
        }

        for (int sq = 0; sq < 64; ++sq) {
            U64 attacks = 0;
            U64 king = 1ULL << sq;

            if (sq + 8 < 64) attacks |= (king << 8);
            if (sq - 8 >= 0) attacks |= (king >> 8);

            if (sq + 1 < 64) attacks |= (king << 1) & BoardConstants::NOT_FILE_A;
            if (sq + 9 < 64) attacks |= (king << 9) & BoardConstants::NOT_FILE_A;
            if (sq - 7 >= 0) attacks |= (king >> 7) & BoardConstants::NOT_FILE_A;

            if (sq - 1 >= 0) attacks |= (king >> 1) & BoardConstants::NOT_FILE_H;
            if (sq + 7 < 64) attacks |= (king << 7) & BoardConstants::NOT_FILE_H;
            if (sq - 9 >= 0) attacks |= (king >> 9) & BoardConstants::NOT_FILE_H;

            KING_ATTACKS[sq] = attacks;
        }
    }

    U64 get_sliding_moves(int sq, const std::vector<int>& offsets, U64 friendly_mask, U64 enemy_mask) {
        U64 moves_bb = 0;
        for (int offset : offsets) {
            int current_sq = sq;
            while (true) {
                int rank_prev = current_sq / 8;
                int file_prev = current_sq % 8;

                current_sq += offset;
                if (current_sq < 0 || current_sq > 63) {
                    break;
                }

                int rank_curr = current_sq / 8;
                int file_curr = current_sq % 8;

                if ((offset == 1 || offset == -1) && rank_curr != rank_prev) {
                    break;
                }
                if ((offset == 7 || offset == -7 || offset == 9 || offset == -9) && std::abs(file_curr - file_prev) > 1) {
                    break;
                }

                U64 target_mask = 1ULL << current_sq;
                if (target_mask & friendly_mask) {
                    break;
                }

                moves_bb |= target_mask;
                if (target_mask & enemy_mask) {
                    break;
                }
            }
        }
        return moves_bb;
    }

    U64 get_piece_moves(int sq, int piece_idx, U64 friendly_mask, U64 enemy_mask, U64 occupied, int en_passant_sq) {
        U64 moves_bb = 0;

        if (piece_idx == 1 || piece_idx == 7) {
            moves_bb = KNIGHT_ATTACKS[sq] & ~friendly_mask;
        } else if (piece_idx == 5 || piece_idx == 11) {
            moves_bb = KING_ATTACKS[sq] & ~friendly_mask;
        } else if (piece_idx == 3 || piece_idx == 9) {
            moves_bb = get_sliding_moves(sq, ROOK_OFFSETS, friendly_mask, enemy_mask);
        } else if (piece_idx == 2 || piece_idx == 8) {
            moves_bb = get_sliding_moves(sq, BISHOP_OFFSETS, friendly_mask, enemy_mask);
        } else if (piece_idx == 4 || piece_idx == 10) {
            moves_bb = get_sliding_moves(sq, QUEEN_OFFSETS, friendly_mask, enemy_mask);
        } else if (piece_idx == 0) {
            int forward = sq + 8;
            if (forward <= 63 && !((1ULL << forward) & occupied)) {
                moves_bb |= (1ULL << forward);
                if (((1ULL << sq) & BoardConstants::RANK_2) && !((1ULL << (sq + 16)) & occupied)) {
                    moves_bb |= (1ULL << (sq + 16));
                }
            }
            int cap_offsets[] = {7, 9};
            U64 masks[] = {BoardConstants::NOT_FILE_H, BoardConstants::NOT_FILE_A};
            for (int i = 0; i < 2; ++i) {
                int target_sq = sq + cap_offsets[i];
                if (target_sq <= 63) {
                    U64 target_mask = 1ULL << target_sq;
                    if (target_mask & masks[i]) {
                        if (target_mask & enemy_mask) {
                            moves_bb |= target_mask;
                        } else if (en_passant_sq != -1 && target_sq == en_passant_sq) {
                            moves_bb |= target_mask;
                        }
                    }
                }
            }
        } else if (piece_idx == 6) {
            int forward = sq - 8;
            if (forward >= 0 && !((1ULL << forward) & occupied)) {
                moves_bb |= (1ULL << forward);
                if (((1ULL << sq) & BoardConstants::RANK_7) && !((1ULL << (sq - 16)) & occupied)) {
                    moves_bb |= (1ULL << (sq - 16));
                }
            }
            int cap_offsets[] = {-7, -9};
            U64 masks[] = {BoardConstants::NOT_FILE_A, BoardConstants::NOT_FILE_H};
            for (int i = 0; i < 2; ++i) {
                int target_sq = sq + cap_offsets[i];
                if (target_sq >= 0) {
                    U64 target_mask = 1ULL << target_sq;
                    if (target_mask & masks[i]) {
                        if (target_mask & enemy_mask) {
                            moves_bb |= target_mask;
                        } else if (en_passant_sq != -1 && target_sq == en_passant_sq) {
                            moves_bb |= target_mask;
                        }
                    }
                }
            }
        }

        return moves_bb;
    }
}
