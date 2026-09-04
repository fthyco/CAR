#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include "../model/rl/mcts_core/mcts.h"
#include "chess_env.h"

struct GameRecord {
    std::vector<std::vector<float>> states;

    std::vector<std::vector<float>> policies;

    std::vector<float> values;

    float    outcome;
    int      num_moves;
    uint64_t game_id;
};

class SelfPlaySession {
public:
    SelfPlaySession(const std::string& model_path,
                    bool   use_cuda           = false,
                    int    searches           = 200,
                    float  c_puct             = 1.25f,
                    float  d_alpha            = 0.3f,
                    float  d_eps              = 0.25f,
                    int    temperature_cutoff = 30,
                    int    n_workers          = 1,
                    int    mate_search_depth  = 0);

    std::vector<GameRecord> run_games(int num_games);

    void update_model(const std::string& new_model_path);

    void set_baseline_searches(int searches);

    IterationMetrics get_iteration_metrics() const;
    void reset_iteration_metrics();


private:
    static GameRecord play_one_game(FastMCTS& mcts,
                                    ChessEnv&  env,
                                    int        temperature_cutoff,
                                    uint64_t   game_id);

    FastMCTS    mcts_;
    ChessEnv    env_;
    int         temperature_cutoff_;
    int         n_workers_;
    uint64_t    game_counter_ = 0;
    std::mutex  counter_mutex_;
    std::shared_mutex model_mutex_;
};
