#include "self_play_session.h"
#include <stdexcept>
#include <iostream>
#include <random>
#include <thread>
#include <future>
#include <algorithm>
#include <shared_mutex>

#include <chrono>

SelfPlaySession::SelfPlaySession(const std::string& model_path,
                                 bool   use_cuda,
                                 int    searches,
                                 float  c_puct,
                                 float  d_alpha,
                                 float  d_eps,
                                 int    temperature_cutoff,
                                 int    n_workers,
                                 int    mate_search_depth)
    : mcts_(model_path, use_cuda, searches, c_puct, d_alpha, d_eps, mate_search_depth),
      temperature_cutoff_(temperature_cutoff),
      n_workers_(std::max(1, n_workers))
{
    auto now = std::chrono::system_clock::now().time_since_epoch();
    game_counter_ = std::chrono::duration_cast<std::chrono::microseconds>(now).count();

    std::cout << "[SelfPlaySession] model=" << model_path
              << "  searches=" << searches
              << "  workers="  << n_workers_
              << "  mate_depth=" << mate_search_depth << "\n";
}

void SelfPlaySession::update_model(const std::string& new_model_path) {
    std::unique_lock<std::shared_mutex> lk(model_mutex_);
    mcts_ = FastMCTS(
        new_model_path,
        mcts_.use_cuda,
        mcts_.num_searches,
        mcts_.c_puct,
        mcts_.dirichlet_alpha,
        mcts_.dirichlet_epsilon,
        mcts_.mate_search_depth
    );
    mcts_.clear_cache();
    std::cout << "[SelfPlaySession] Model reloaded: " << new_model_path << "\n";
}

void SelfPlaySession::set_baseline_searches(int searches) {
    std::unique_lock<std::shared_mutex> lk(model_mutex_);
}


std::vector<GameRecord> SelfPlaySession::run_games(int num_games) {
    std::vector<GameRecord> records;
    records.reserve(num_games);

    if (n_workers_ == 1 || num_games == 1) {
        std::shared_lock<std::shared_mutex> model_lk(model_mutex_);
        mcts_.clear_cache();
        for (int i = 0; i < num_games; ++i) {
            uint64_t gid;
            { std::lock_guard<std::mutex> lk(counter_mutex_); gid = game_counter_++; }
            records.push_back(play_one_game(mcts_, env_, temperature_cutoff_, gid));
        }
        return records;
    }

    int actual_workers = std::min(n_workers_, num_games);

    std::vector<uint64_t> game_ids(num_games);
    {
        std::lock_guard<std::mutex> lk(counter_mutex_);
        for (int i = 0; i < num_games; ++i)
            game_ids[i] = game_counter_++;
    }

    std::vector<std::future<std::pair<std::vector<GameRecord>, IterationMetrics>>> futures;
    futures.reserve(actual_workers);

    int base  = num_games / actual_workers;
    int extra = num_games % actual_workers;
    int start = 0;

    std::vector<FastMCTS> cloned_workers;
    cloned_workers.reserve(actual_workers);
    {
        std::shared_lock<std::shared_mutex> model_lk(model_mutex_);
        for (int w = 0; w < actual_workers; ++w) {
            cloned_workers.push_back(mcts_.clone());
        }
    }

    for (int w = 0; w < actual_workers; ++w) {
        int count = base + (w < extra ? 1 : 0);
        int end   = start + count;

        std::vector<uint64_t> worker_ids(game_ids.begin() + start,
                                         game_ids.begin() + end);
        start = end;

        FastMCTS worker_mcts = std::move(cloned_workers[w]);
        int      t_cutoff    = temperature_cutoff_;

        futures.push_back(std::async(std::launch::async,
            [wm = std::move(worker_mcts), ids = std::move(worker_ids), t_cutoff]
            () mutable -> std::pair<std::vector<GameRecord>, IterationMetrics>
            {
                ChessEnv local_env;
                std::vector<GameRecord> local_records;
                local_records.reserve(ids.size());
                wm.clear_cache();
                for (uint64_t gid : ids) {
                    local_records.push_back(
                        play_one_game(wm, local_env, t_cutoff, gid));
                }
                return {local_records, wm.iteration_metrics};
            }
        ));
    }

    for (auto& f : futures) {
        auto result = f.get();
        for (auto& r : result.first) {
            records.push_back(std::move(r));
        }
        std::lock_guard<std::shared_mutex> lk(model_mutex_);
        mcts_.iteration_metrics.merge(result.second);
    }

    return records;
}

GameRecord SelfPlaySession::play_one_game(FastMCTS& mcts,
                                          ChessEnv&  env,
                                          int        temperature_cutoff,
                                          uint64_t   game_id)
{
    GameRecord rec;
    rec.game_id   = game_id;
    rec.num_moves = 0;
    rec.outcome   = 0.0f;

    EnvironmentState state = env.get_initial_state();
    mcts.clear_cache();

    struct MoveData {
        std::vector<float> encoded_state;
        std::vector<float> policy;
        int                player;
    };
    std::vector<MoveData> move_history;

    std::mt19937 rng(std::random_device{}());

    int move_number = 0;
    while (true) {
        float temperature = (move_number < temperature_cutoff) ? 1.0f : 0.0f;

        auto search_result = mcts.search(state, temperature);
        std::vector<float> policy = std::move(search_result.first);

        std::vector<float> encoded   = env.get_encoded_state(state);
        int current_player           = state.state.turn;

        move_history.push_back({ std::move(encoded), policy, current_player });

        std::discrete_distribution<int> dist(policy.begin(), policy.end());
        int action_idx = dist(rng);

        auto it = env.idx_to_move.find(action_idx);
        if (it == env.idx_to_move.end()) {
            auto legal = env.get_legal_moves(state);
            if (legal.empty()) break;
            state = env.get_next_state(state, legal[0]);
        } else {
            state = env.get_next_state(state, it->second);
        }
        ++move_number;

        auto [is_terminated, value] = env.get_value_and_terminated(state);
        if (is_terminated != 0.0f) {
            rec.outcome = value;
            break;
        }

        if (move_number >= 512) {
            rec.outcome = 0.0f;
            break;
        }
    }

    rec.num_moves = static_cast<int>(move_history.size());

    rec.states.resize(rec.num_moves);
    rec.policies.resize(rec.num_moves);
    rec.values.resize(rec.num_moves);

    float v = -rec.outcome;
    for (int i = rec.num_moves - 1; i >= 0; --i) {
        rec.states[i]   = std::move(move_history[i].encoded_state);
        rec.policies[i] = std::move(move_history[i].policy);
        rec.values[i]   = v;
        v = -v;
    }

    return rec;
}

IterationMetrics SelfPlaySession::get_iteration_metrics() const {
    return mcts_.iteration_metrics;
}

void SelfPlaySession::reset_iteration_metrics() {
    std::unique_lock<std::shared_mutex> lk(model_mutex_);
    mcts_.iteration_metrics.reset();
}
