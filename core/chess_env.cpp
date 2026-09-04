#include "chess_env.h"
#include "validator.h"
#include "lookups.h"
#include "board.h"
#include "zobrist.h"
#include <iostream>

std::string EnvironmentState::fen() const {
    return state.to_fen(pieces);
}

EnvironmentState EnvironmentState::load_from_encoded(const std::vector<float>& encoded) {
    EnvironmentState env_state;
    env_state.pieces = Pieces();

    for (int plane = 0; plane < 12; ++plane) {
        env_state.pieces.bitboards[plane] = 0;
        for (int sq = 0; sq < 64; ++sq) {
            int rank = sq / 8;
            int file = sq % 8;
            if (encoded[plane * 64 + rank * 8 + file] > 0.5f) {
                env_state.pieces.set_piece(plane, sq);
            }
        }
    }

    env_state.state.turn = (encoded[12 * 64] > 0.5f) ? 0 : 1;

    env_state.state.castling_rights = 0;
    if (encoded[13 * 64] > 0.5f) env_state.state.castling_rights |= 0b1000;
    if (encoded[14 * 64] > 0.5f) env_state.state.castling_rights |= 0b0100;
    if (encoded[15 * 64] > 0.5f) env_state.state.castling_rights |= 0b0010;
    if (encoded[16 * 64] > 0.5f) env_state.state.castling_rights |= 0b0001;

    env_state.state.en_passant_sq = -1;
    for (int sq = 0; sq < 64; ++sq) {
        int rank = sq / 8;
        int file = sq % 8;
        if (encoded[17 * 64 + rank * 8 + file] > 0.5f) {
            env_state.state.en_passant_sq = sq;
            break;
        }
    }

    env_state.state.halfmove_clock = 0;
    env_state.state.fullmove_number = 1;

    env_state.state.position_hash = Zobrist::compute_hash(
        env_state.pieces, env_state.state.turn,
        env_state.state.castling_rights, env_state.state.en_passant_sq);
    env_state.state.position_history.clear();
    env_state.state.position_history.push_back(env_state.state.position_hash);

    return env_state;
}


ChessEnv::ChessEnv() {
    _initialize_move_mappings();
    action_size = move_to_idx.size();
    Lookups::precompute_attacks();
    Zobrist::init();
}

void ChessEnv::_initialize_move_mappings() {
    int idx = 0;
    std::string files = "abcdefgh";
    std::string ranks = "12345678";
    std::vector<std::string> squares;
    for (char f : files) {
        for (char r : ranks) {
            squares.push_back(std::string(1, f) + std::string(1, r));
        }
    }

    for (const auto& sq1 : squares) {
        for (const auto& sq2 : squares) {
            if (sq1 != sq2) {
                std::string uci = sq1 + sq2;
                move_to_idx[uci] = idx;
                idx_to_move[idx] = uci;
                idx++;

                if (sq2[1] == '1' || sq2[1] == '8') {
                    std::string promos[] = {"q", "r", "b", "n"};
                    for (const auto& promo : promos) {
                        std::string p_uci = sq1 + sq2 + promo;
                        move_to_idx[p_uci] = idx;
                        idx_to_move[idx] = p_uci;
                        idx++;
                    }
                }
            }
        }
    }
}

EnvironmentState ChessEnv::get_initial_state() {
    EnvironmentState env_state;
    env_state.pieces = Pieces();
    env_state.state = GameState(0, 0b1111, -1, 0, 1);
    env_state.state.position_hash = Zobrist::compute_hash(
        env_state.pieces, env_state.state.turn,
        env_state.state.castling_rights, env_state.state.en_passant_sq);
    env_state.state.position_history.push_back(env_state.state.position_hash);
    return env_state;
}

EnvironmentState ChessEnv::get_state_from_fen(const std::string& fen) {
    EnvironmentState env_state;
    env_state.pieces = Pieces::load_from_fen(fen);
    env_state.state = GameState::load_from_fen(fen);
    env_state.state.position_hash = Zobrist::compute_hash(
        env_state.pieces, env_state.state.turn,
        env_state.state.castling_rights, env_state.state.en_passant_sq);
    env_state.state.position_history.push_back(env_state.state.position_hash);
    return env_state;
}

EnvironmentState ChessEnv::get_next_state(const EnvironmentState& env_state, const std::string& action_uci) {
    EnvironmentState next = env_state;
    int src_file = action_uci[0] - 'a';
    int src_rank = action_uci[1] - '1';
    int dst_file = action_uci[2] - 'a';
    int dst_rank = action_uci[3] - '1';
    int src = src_rank * 8 + src_file;
    int dst = dst_rank * 8 + dst_file;

    int piece_idx = next.pieces.get_piece_at(src);
    int captured_idx = next.pieces.get_piece_at(dst);

    bool is_ep = false;
    if ((piece_idx == WP || piece_idx == BP) && dst == next.state.en_passant_sq) {
        is_ep = true;
        captured_idx = piece_idx == WP ? BP : WP;
        int cap_sq = piece_idx == WP ? dst - 8 : dst + 8;
        next.pieces.clear_piece(captured_idx, cap_sq);
    } else if (captured_idx != -1) {
        next.pieces.clear_piece(captured_idx, dst);
    }

    next.pieces.clear_piece(piece_idx, src);
    next.pieces.set_piece(piece_idx, dst);

    if (piece_idx == WK && src == 4) {
        if (dst == 6) { next.pieces.clear_piece(WR, 7); next.pieces.set_piece(WR, 5); }
        if (dst == 2) { next.pieces.clear_piece(WR, 0); next.pieces.set_piece(WR, 3); }
    } else if (piece_idx == BK && src == 60) {
        if (dst == 62) { next.pieces.clear_piece(BR, 63); next.pieces.set_piece(BR, 61); }
        if (dst == 58) { next.pieces.clear_piece(BR, 56); next.pieces.set_piece(BR, 59); }
    }

    if (action_uci.length() == 5) {
        next.pieces.clear_piece(piece_idx, dst);
        char promo = action_uci[4];
        int offset = next.state.turn == 0 ? 0 : 6;
        if (promo == 'q') next.pieces.set_piece(WQ + offset, dst);
        else if (promo == 'r') next.pieces.set_piece(WR + offset, dst);
        else if (promo == 'b') next.pieces.set_piece(WB + offset, dst);
        else if (promo == 'n') next.pieces.set_piece(WN + offset, dst);
    }

    next.state.en_passant_sq = -1;
    if (piece_idx == WP && dst == src + 16) next.state.en_passant_sq = src + 8;
    else if (piece_idx == BP && dst == src - 16) next.state.en_passant_sq = src - 8;

    if (piece_idx == WK) next.state.castling_rights &= ~0b1100;
    else if (piece_idx == BK) next.state.castling_rights &= ~0b0011;
    if (src == 0 || dst == 0) next.state.castling_rights &= ~0b0100;
    if (src == 7 || dst == 7) next.state.castling_rights &= ~0b1000;
    if (src == 56 || dst == 56) next.state.castling_rights &= ~0b0001;
    if (src == 63 || dst == 63) next.state.castling_rights &= ~0b0010;
    bool is_pawn = (piece_idx == WP || piece_idx == BP);
    bool is_capture = (captured_idx != -1) || is_ep;
    if (is_pawn || is_capture) {
        next.state.halfmove_clock = 0;
    } else {
        next.state.halfmove_clock++;
    }

    if (next.state.turn == 1) {
    }

    next.state.change_turn();

    if (next.state.turn == 0) {
        next.state.fullmove_number++;
    }

    next.state.position_hash = Zobrist::compute_hash(
        next.pieces, next.state.turn,
        next.state.castling_rights, next.state.en_passant_sq);
    next.state.position_history.push_back(next.state.position_hash);

    return next;
}

std::vector<int> ChessEnv::get_valid_moves_mask(const EnvironmentState& env_state) {
    std::vector<int> valid_moves(action_size, 0);
    std::vector<std::string> legal_moves = get_legal_moves(env_state);
    for (const auto& uci : legal_moves) {
        if (move_to_idx.find(uci) != move_to_idx.end()) {
            valid_moves[move_to_idx.at(uci)] = 1;
        }
    }
    return valid_moves;
}

std::vector<std::string> ChessEnv::get_legal_moves(const EnvironmentState& env_state) {
    std::vector<std::string> moves;
    Pieces pieces = env_state.pieces;
    int turn = env_state.state.turn;
    bool is_white = (turn == 0);
    U64 friendly_mask = is_white ? pieces.get_white_mask() : pieces.get_black_mask();
    U64 enemy_mask = is_white ? pieces.get_black_mask() : pieces.get_white_mask();
    U64 occupied = friendly_mask | enemy_mask;

    int start_idx = is_white ? WP : BP;
    int end_idx = is_white ? WK : BK;

    for (int p_idx = start_idx; p_idx <= end_idx; ++p_idx) {
        U64 bb = pieces.bitboards[p_idx];
        while (bb) {
            int sq = __builtin_ctzll(bb);
            U64 pseudo = Lookups::get_piece_moves(sq, p_idx, friendly_mask, enemy_mask, occupied, env_state.state.en_passant_sq);
            U64 legal = MoveValidator::generate_legal_moves(sq, p_idx, pieces, pseudo, env_state.state.castling_rights, env_state.state.en_passant_sq);

            while (legal) {
                int target = __builtin_ctzll(legal);
                std::string sq_str = std::string(1, 'a' + sq % 8) + std::string(1, '1' + sq / 8);
                std::string target_str = std::string(1, 'a' + target % 8) + std::string(1, '1' + target / 8);

                if ((p_idx == WP && target / 8 == 7) || (p_idx == BP && target / 8 == 0)) {
                    moves.push_back(sq_str + target_str + "q");
                    moves.push_back(sq_str + target_str + "r");
                    moves.push_back(sq_str + target_str + "b");
                    moves.push_back(sq_str + target_str + "n");
                } else {
                    moves.push_back(sq_str + target_str);
                }
                legal &= legal - 1;
            }
            bb &= bb - 1;
        }
    }
    return moves;
}

std::pair<float, float> ChessEnv::get_value_and_terminated(const EnvironmentState& env_state) {
    if (env_state.state.halfmove_clock >= 100) {
        return {1.0f, 0.0f};
    }

    if (env_state.state.position_history.size() >= 3) {
        int count = 0;
        uint64_t current_hash = env_state.state.position_hash;
        for (const auto& h : env_state.state.position_history) {
            if (h == current_hash) count++;
        }
        if (count >= 3) {
            return {1.0f, 0.0f};
        }
    }

    {
        int total = __builtin_popcountll(env_state.pieces.get_occupied_mask());
        if (total == 2) {
            return {1.0f, 0.0f};
        }
        if (total == 3) {
            if (env_state.pieces.bitboards[WN] || env_state.pieces.bitboards[BN] ||
                env_state.pieces.bitboards[WB] || env_state.pieces.bitboards[BB]) {
                return {1.0f, 0.0f};
            }
        }
        if (total == 4 && env_state.pieces.bitboards[WB] && env_state.pieces.bitboards[BB]) {
            U64 light_squares = 0x55AA55AA55AA55AAULL;
            bool w_light = (env_state.pieces.bitboards[WB] & light_squares) != 0;
            bool b_light = (env_state.pieces.bitboards[BB] & light_squares) != 0;
            if (w_light == b_light) {
                return {1.0f, 0.0f};
            }
        }
    }

    std::vector<std::string> legal_moves = get_legal_moves(env_state);
    if (legal_moves.empty()) {
        bool is_white = (env_state.state.turn == 0);
        int king_idx = is_white ? WK : BK;
        U64 king_bb = env_state.pieces.bitboards[king_idx];
        int king_sq = king_bb ? __builtin_ctzll(king_bb) : -1;
        bool in_check = king_sq != -1 && MoveValidator::is_square_attacked(king_sq, !is_white, env_state.pieces);

        if (in_check) {
            return {1.0f, -1.0f};
        } else {
            return {1.0f, 0.0f};
        }
    }
    return {0.0f, 0.0f};
}

std::vector<float> ChessEnv::get_encoded_state(const EnvironmentState& env_state) {
    std::vector<float> encoded(18 * 8 * 8, 0.0f);

    for (int plane = 0; plane < 12; ++plane) {
        U64 bb = env_state.pieces.bitboards[plane];
        while (bb) {
            int sq = __builtin_ctzll(bb);
            int rank = sq / 8;
            int file = sq % 8;
            encoded[plane * 64 + rank * 8 + file] = 1.0f;
            bb &= bb - 1;
        }
    }

    if (env_state.state.turn == 0) {
        for (int i = 0; i < 64; ++i) encoded[12 * 64 + i] = 1.0f;
    }

    if (env_state.state.castling_rights & 0b1000) {
        for (int i = 0; i < 64; ++i) encoded[13 * 64 + i] = 1.0f;
    }
    if (env_state.state.castling_rights & 0b0100) {
        for (int i = 0; i < 64; ++i) encoded[14 * 64 + i] = 1.0f;
    }
    if (env_state.state.castling_rights & 0b0010) {
        for (int i = 0; i < 64; ++i) encoded[15 * 64 + i] = 1.0f;
    }
    if (env_state.state.castling_rights & 0b0001) {
        for (int i = 0; i < 64; ++i) encoded[16 * 64 + i] = 1.0f;
    }
    if (env_state.state.en_passant_sq != -1) {
        int ep = env_state.state.en_passant_sq;
        int rank = ep / 8;
        int file = ep % 8;
        encoded[17 * 64 + rank * 8 + file] = 1.0f;
    }

    return encoded;
}
