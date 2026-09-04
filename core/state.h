#pragma once

#include "bitboards.h"
#include <string>
#include <vector>
#include <cstdint>

struct PromotionData {
    int piece_idx;
    int square;
};

struct StateSnapshot {
    int turn;
    int castling_rights;
    int en_passant_sq;
    bool is_in_check;
    bool has_promotion;
};

class GameState {
public:
    int turn;
    int castling_rights;
    int en_passant_sq;
    int halfmove_clock;
    int fullmove_number;
    bool is_in_check;
    bool has_pending_promotion;

    uint64_t position_hash;
    std::vector<uint64_t> position_history;

    std::vector<StateSnapshot> history;
    std::vector<std::string> move_log;

    GameState(int turn = 0, int castling_rights = 0b1111, int en_passant_sq = -1,
             int halfmove_clock = 0, int fullmove_number = 1);

    static GameState load_from_fen(const std::string& fen);
    std::string to_fen(const Pieces& pieces) const;

    void change_turn();
    void update_castling_rights(int new_rights);
    void handle_castling_rights_on_move(int from_sq, int to_sq);

    void set_en_passant(int square);
    void clear_en_passant();

    void set_check(bool status);

    void set_promotion();
    void clear_promotion();

    void push_to_history();
    bool pop_from_history();
};
