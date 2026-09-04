#include "validator.h"
#include "lookups.h"
#include "board.h"

bool MoveValidator::is_square_attacked(int sq, bool attacker_is_white, const Pieces& pieces) {
    int pawn_idx   = attacker_is_white ? WP : BP;
    int knight_idx = attacker_is_white ? WN : BN;
    int bishop_idx = attacker_is_white ? WB : BB;
    int rook_idx   = attacker_is_white ? WR : BR;
    int queen_idx  = attacker_is_white ? WQ : BQ;
    int king_idx   = attacker_is_white ? WK : BK;

    U64 occupied = pieces.get_occupied_mask();

    if (Lookups::KNIGHT_ATTACKS[sq] & pieces.bitboards[knight_idx]) {
        return true;
    }

    if (Lookups::KING_ATTACKS[sq] & pieces.bitboards[king_idx]) {
        return true;
    }

    if (attacker_is_white) {
        U64 pawn_attacks = 0;
        if (sq >= 7) pawn_attacks |= (1ULL << (sq - 7)) & BoardConstants::NOT_FILE_A;
        if (sq >= 9) pawn_attacks |= (1ULL << (sq - 9)) & BoardConstants::NOT_FILE_H;
        if (pawn_attacks & pieces.bitboards[pawn_idx]) {
            return true;
        }
    } else {
        U64 pawn_attacks = 0;
        if (sq <= 56) pawn_attacks |= (1ULL << (sq + 7)) & BoardConstants::NOT_FILE_H;
        if (sq <= 54) pawn_attacks |= (1ULL << (sq + 9)) & BoardConstants::NOT_FILE_A;
        if (pawn_attacks & pieces.bitboards[pawn_idx]) {
            return true;
        }
    }

    U64 straight_attacks = Lookups::get_sliding_moves(sq, Lookups::ROOK_OFFSETS, 0, occupied);
    if (straight_attacks & (pieces.bitboards[rook_idx] | pieces.bitboards[queen_idx])) {
        return true;
    }

    U64 diagonal_attacks = Lookups::get_sliding_moves(sq, Lookups::BISHOP_OFFSETS, 0, occupied);
    if (diagonal_attacks & (pieces.bitboards[bishop_idx] | pieces.bitboards[queen_idx])) {
        return true;
    }

    return false;
}

U64 MoveValidator::generate_legal_moves(int sq, int piece_idx, Pieces& pieces, U64 pseudo_moves_bb, int castling_rights, int en_passant_sq) {
    U64 legal_moves_bb = 0;
    bool is_white = piece_idx < 6;
    int king_idx = is_white ? WK : BK;

    std::vector<int> target_squares;
    U64 temp_bb = pseudo_moves_bb;
    while (temp_bb) {

        int target_sq = __builtin_ctzll(temp_bb);
        target_squares.push_back(target_sq);
        temp_bb &= temp_bb - 1;
    }

    for (int target_sq : target_squares) {
        bool is_en_passant = (piece_idx == WP || piece_idx == BP) && target_sq == en_passant_sq;
        int ep_capture_sq = -1;
        int captured_piece_idx = pieces.get_piece_at(target_sq);

        if (is_en_passant) {
            ep_capture_sq = (piece_idx == WP) ? target_sq - 8 : target_sq + 8;
            captured_piece_idx = pieces.get_piece_at(ep_capture_sq);
        }

        pieces.clear_piece(piece_idx, sq);
        if (captured_piece_idx != -1) {
            int capture_target = is_en_passant ? ep_capture_sq : target_sq;
            pieces.clear_piece(captured_piece_idx, capture_target);
        }
        pieces.set_piece(piece_idx, target_sq);

        int king_sq = -1;
        if (piece_idx == king_idx) {
            king_sq = target_sq;
        } else {
            U64 king_bb = pieces.bitboards[king_idx];
            if (king_bb) {
                king_sq = __builtin_ctzll(king_bb);
            }
        }

        if (king_sq != -1) {
            bool is_in_check = is_square_attacked(king_sq, !is_white, pieces);
            if (!is_in_check) {
                legal_moves_bb |= (1ULL << target_sq);
            }
        }

        pieces.clear_piece(piece_idx, target_sq);
        pieces.set_piece(piece_idx, sq);
        if (captured_piece_idx != -1) {
            int capture_target = is_en_passant ? ep_capture_sq : target_sq;
            pieces.set_piece(captured_piece_idx, capture_target);
        }
    }

    if (piece_idx == king_idx) {
        U64 occupied = pieces.get_occupied_mask();
        bool enemy_color = !is_white;

        if (is_white && sq == 4) {
            if ((castling_rights & 0b1000) && !(occupied & 0x60)) {
                if (!is_square_attacked(4, enemy_color, pieces) &&
                    !is_square_attacked(5, enemy_color, pieces) &&
                    !is_square_attacked(6, enemy_color, pieces)) {
                    legal_moves_bb |= (1ULL << 6);
                }
            }
            if ((castling_rights & 0b0100) && !(occupied & 0x0E)) {
                if (!is_square_attacked(4, enemy_color, pieces) &&
                    !is_square_attacked(3, enemy_color, pieces) &&
                    !is_square_attacked(2, enemy_color, pieces)) {
                    legal_moves_bb |= (1ULL << 2);
                }
            }
        } else if (!is_white && sq == 60) {
            if ((castling_rights & 0b0010) && !(occupied & 0x6000000000000000ULL)) {
                if (!is_square_attacked(60, enemy_color, pieces) &&
                    !is_square_attacked(61, enemy_color, pieces) &&
                    !is_square_attacked(62, enemy_color, pieces)) {
                    legal_moves_bb |= (1ULL << 62);
                }
            }
            if ((castling_rights & 0b0001) && !(occupied & 0x0E00000000000000ULL)) {
                if (!is_square_attacked(60, enemy_color, pieces) &&
                    !is_square_attacked(59, enemy_color, pieces) &&
                    !is_square_attacked(58, enemy_color, pieces)) {
                    legal_moves_bb |= (1ULL << 58);
                }
            }
        }
    }

    return legal_moves_bb;
}
