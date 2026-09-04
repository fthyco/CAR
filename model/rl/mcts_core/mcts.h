#pragma once

#include <torch/script.h>
#include <vector>
#include <unordered_map>
#include <string>
#include <memory>
#include <random>
#include <future>
#include "../../../core/chess_env.h"

struct SearchMetrics {
    float search_ms              = 0.0f;
    int   searches_done          = 0;
    int   nodes_expanded         = 0;
};

struct IterationMetrics {
    SearchMetrics totals;
    int count = 0;

    void accumulate(const SearchMetrics& m) {
        totals.search_ms              += m.search_ms;
        totals.searches_done          += m.searches_done;
        totals.nodes_expanded         += m.nodes_expanded;
        count++;
    }

    void merge(const IterationMetrics& other) {
        totals.search_ms              += other.totals.search_ms;
        totals.searches_done          += other.totals.searches_done;
        totals.nodes_expanded         += other.totals.nodes_expanded;
        count += other.count;
    }

    SearchMetrics average() const {
        SearchMetrics avg;
        if (count == 0) return avg;
        float c = (float)count;
        avg.search_ms              = totals.search_ms / c;
        avg.searches_done          = totals.searches_done / count;
        avg.nodes_expanded         = totals.nodes_expanded / count;
        return avg;
    }

    void reset() {
        totals = SearchMetrics();
        count = 0;
    }
};


struct MCTSNode {
    EnvironmentState state;
    std::string action_uci;
    MCTSNode* parent;
    std::unordered_map<std::string, std::unique_ptr<MCTSNode>> children;

    int visit_count;
    float value_sum;
    float prior_prob;
    bool noise_added;
    bool is_terminal;

    MCTSNode(const EnvironmentState& st, const std::string& act = "", MCTSNode* p = nullptr, float prior = 0.0f)
        : state(st), action_uci(act), parent(p), visit_count(0), value_sum(0.0f), prior_prob(prior), noise_added(false), is_terminal(false) {}

    bool is_expanded() const { return !children.empty(); }

    float value() const {
        if (visit_count == 0) return 0.0f;
        return value_sum / visit_count;
    }
};

struct NNCacheEntry {
    std::vector<float> policy;
    float value;
};

class FastMCTS {
public:
    bool        use_cuda;
    int         num_searches;
    float       c_puct;
    float       dirichlet_alpha;
    float       dirichlet_epsilon;
    int         last_max_depth = 0;
    std::string model_path;


    FastMCTS(const std::string& model_path,
             bool  use_cuda    = false,
             int   searches    = 100,
             float puct        = 1.25f,
             float d_alpha     = 0.3f,
             float d_eps       = 0.25f,
             int   mate_depth  = 2);

    void clear_cache();
    int  get_last_max_depth() const { return last_max_depth; }

    SearchMetrics  last_search_metrics;
    IterationMetrics iteration_metrics;

    std::unique_ptr<MCTSNode> root;
    int mate_search_depth;

    std::pair<std::vector<float>, float> search(const EnvironmentState& initial_state, float temperature = 1.0f, bool use_asbp = true);

    std::tuple<std::vector<std::string>, std::vector<std::vector<float>>, std::vector<float>, float> search_trajectory(
        const EnvironmentState& initial_state,
        int total_budget,
        const std::vector<int>& checkpoints,
        float temperature = 1.0f);

    std::pair<std::vector<std::vector<float>>, std::vector<float>> search_batch(
        const std::vector<EnvironmentState>& states,
                                                float temperature = 1.0f,
                                                bool use_asbp = true,
                                                int n_workers = 6);

    FastMCTS clone() const;

private:
    ChessEnv env;
    torch::jit::script::Module module;

    static constexpr size_t MAX_CACHE_SIZE = 150'000;
    static constexpr size_t EVICT_TO       =  75'000;

    std::unordered_map<uint64_t, NNCacheEntry> nn_cache;
    std::vector<uint64_t>                      cache_order;

    void evict_cache_half();

    std::mt19937 rng;
    MCTSNode* select_child(MCTSNode* node);
    float     ucb_score(MCTSNode* parent, MCTSNode* child);
    void      backpropagate(MCTSNode* node, float value);

    std::pair<std::vector<float>, float>
    nn_forward(const EnvironmentState&        state,
               const std::vector<std::string>& legal_uci);

    void add_dirichlet_noise(MCTSNode* node);
};
