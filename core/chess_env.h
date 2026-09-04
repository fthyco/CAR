#pragma once

#include "state.h"
#include "bitboards.h"
#include <vector>
#include <string>
#include <unordered_map>

struct EnvironmentState {
    Pieces pieces;
    GameState state;

    std::string fen() const;
    static EnvironmentState load_from_encoded(const std::vector<float>& encoded);
};

class ChessEnv {
public:
    std::unordered_map<std::string, int> move_to_idx;
    std::unordered_map<int, std::string> idx_to_move;
    int action_size;

    ChessEnv();

    EnvironmentState get_initial_state();
    EnvironmentState get_state_from_fen(const std::string& fen);
    EnvironmentState get_next_state(const EnvironmentState& env_state, const std::string& action_uci);

    std::vector<int> get_valid_moves_mask(const EnvironmentState& env_state);
    std::vector<std::string> get_legal_moves(const EnvironmentState& env_state);

    std::pair<float, float> get_value_and_terminated(const EnvironmentState& env_state);

    std::vector<float> get_encoded_state(const EnvironmentState& env_state);

private:
    void _initialize_move_mappings();
};
