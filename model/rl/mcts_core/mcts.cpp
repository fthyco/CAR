#include "mcts.h"
#include "../../../core/validator.h"
#include <cmath>
#include <iostream>
#include <random>
#include <algorithm>
#include <chrono>
#include <unordered_set>

FastMCTS::FastMCTS(const std::string& path, bool cuda, int searches,
                   float puct, float d_alpha, float d_eps, int mate_depth)
    : use_cuda(cuda), num_searches(searches), c_puct(puct),
      dirichlet_alpha(d_alpha), dirichlet_epsilon(d_eps),
      model_path(path),
      mate_search_depth(mate_depth),
      rng(std::random_device{}())
{
    try {
        module = torch::jit::load(path);
        module.eval();
        if (use_cuda) module.to(torch::kCUDA);
    } catch (const c10::Error& e) {
        std::cerr << "[FastMCTS] Error loading model: " << e.what() << "\n";
        throw std::runtime_error(std::string("Failed to load TorchScript model (ensure it is a .torchscript.pt file): ") + path);
    }

    nn_cache.reserve(MAX_CACHE_SIZE + 1024);
    cache_order.reserve(MAX_CACHE_SIZE + 1024);
}

FastMCTS FastMCTS::clone() const {
    FastMCTS copy(model_path, use_cuda, num_searches,
                  c_puct, dirichlet_alpha, dirichlet_epsilon, mate_search_depth);
    copy.module = module;
    if (use_cuda) copy.module.to(torch::kCUDA);
    copy.module.eval();
    return copy;
}

void FastMCTS::clear_cache() {
    nn_cache.clear();
    cache_order.clear();
    root.reset();
}

void FastMCTS::evict_cache_half() {
    size_t n_evict = cache_order.size() - EVICT_TO;
    for (size_t i = 0; i < n_evict; ++i) {
        nn_cache.erase(cache_order[i]);
    }
    cache_order.erase(cache_order.begin(), cache_order.begin() + (long)n_evict);
}

std::pair<std::vector<float>, float>
FastMCTS::nn_forward(const EnvironmentState&         state,
                     const std::vector<std::string>&  legal_uci)
{
    uint64_t hash = state.state.position_hash;

    auto it = nn_cache.find(hash);
    if (it != nn_cache.end()) {
        return { it->second.policy, it->second.value };
    }

    float value = 0.0f;
    std::vector<float> masked(env.action_size, 0.0f);


    {
        torch::NoGradGuard no_grad;
        std::vector<float> encoded = env.get_encoded_state(state);
        auto opts   = torch::TensorOptions().dtype(torch::kFloat32);
        auto tensor = torch::from_blob(encoded.data(), {1, 18, 8, 8}, opts).clone();

        int L = legal_uci.size();
        std::vector<int64_t> legal_indices(256, 0);
        std::vector<uint8_t> mask_vec(256, 1);


        for (int i = 0; i < L && i < 256; ++i) {
            auto mi = env.move_to_idx.find(legal_uci[i]);
            if (mi != env.move_to_idx.end()) {
                legal_indices[i] = mi->second;
                mask_vec[i] = 0;
            }
        }

        auto opts_long = torch::TensorOptions().dtype(torch::kInt64);
        auto opts_bool = torch::TensorOptions().dtype(torch::kBool);

        auto legal_tensor = torch::from_blob(legal_indices.data(), {1, 256}, opts_long).clone();
        auto mask_tensor = torch::from_blob(mask_vec.data(), {1, 256}, opts_bool).clone();
        auto budget_tensor = torch::full({1, 1}, (float)num_searches, opts);

        if (use_cuda) {
            tensor = tensor.to(torch::kCUDA);
            legal_tensor = legal_tensor.to(torch::kCUDA);
            mask_tensor = mask_tensor.to(torch::kCUDA);
            budget_tensor = budget_tensor.to(torch::kCUDA);
        }

        torch::Tensor logits, val_t;
        bool forward_ok = false;

        try {
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(tensor);
            inputs.push_back(legal_tensor);
            inputs.push_back(mask_tensor);
            inputs.push_back(budget_tensor);
            auto out = module.forward(inputs).toTuple();
            logits  = out->elements()[0].toTensor();
            val_t   = out->elements()[1].toTensor();
            forward_ok = true;
        } catch (const c10::Error& e) {}

        if (!forward_ok) {
            try {
                std::vector<torch::jit::IValue> inputs;
                inputs.push_back(tensor);
                inputs.push_back(legal_tensor);
                inputs.push_back(mask_tensor);
                auto out = module.forward(inputs).toTuple();
                logits  = out->elements()[0].toTensor();
                val_t   = out->elements()[1].toTensor();
                forward_ok = true;
            } catch (const c10::Error& e) {}
        }

        if (!forward_ok) {
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(tensor);
            auto out = module.forward(inputs).toTuple();
            auto full_logits = out->elements()[0].toTensor();
            val_t = out->elements()[1].toTensor();

            if (L > 0) {
                auto legal_slice = legal_tensor.slice(1, 0, L);
                logits = full_logits.gather(1, legal_slice);
            } else {
                logits = torch::empty({1, 0}, full_logits.options());
            }
        }

        value = val_t.item<float>();

        auto probs = torch::softmax(logits, 1).cpu().squeeze(0);
        auto acc   = probs.accessor<float, 1>();

        float sum = 0.0f;
        for (int i = 0; i < L && i < 256; ++i) {
            float p = acc[i];
            masked[legal_indices[i]] = p;
            sum += p;
        }

        if (sum > 0.0f) {
            for (int i = 0; i < L && i < 256; ++i) {
                masked[legal_indices[i]] /= sum;
            }
        } else {
            float uni = 1.0f / (float)L;
            for (int i = 0; i < L && i < 256; ++i) {
                masked[legal_indices[i]] = uni;
            }
        }
    }

    if (nn_cache.size() >= MAX_CACHE_SIZE) {
        evict_cache_half();
    }
    nn_cache[hash] = { masked, value };
    cache_order.push_back(hash);

    return { masked, value };
}

void FastMCTS::add_dirichlet_noise(MCTSNode* node) {
    if (node->children.empty() || dirichlet_epsilon <= 0.0f || dirichlet_alpha <= 0.0f) return;
    std::gamma_distribution<float> gamma(dirichlet_alpha, 1.0f);
    float sum_noise = 0.0f;
    std::vector<float> noise(node->children.size());
    for (auto& n : noise) { n = gamma(rng); sum_noise += n; }

    if (sum_noise <= 0.0f) return;

    int idx = 0;
    for (auto& [key, child] : node->children) {
        float n = noise[idx++] / sum_noise;
        child->prior_prob = (1.0f - dirichlet_epsilon) * child->prior_prob
                          + dirichlet_epsilon * n;
    }
}

static int evaluate_mate(ChessEnv& env, const EnvironmentState& state, int depth) {
    std::vector<std::string> legal_moves = env.get_legal_moves(state);
    if (legal_moves.empty()) {
        bool is_white = (state.state.turn == 0);
        int king_idx  = is_white ? WK : BK;
        U64 king_bb   = state.pieces.bitboards[king_idx];
        int king_sq   = king_bb ? __builtin_ctzll(king_bb) : -1;
        bool in_check = king_sq != -1 && MoveValidator::is_square_attacked(king_sq, !is_white, state.pieces);
        return in_check ? -1 : 0;
    }
    if (depth <= 0) return 0;

    bool all_lose = true;
    for (const auto& uci : legal_moves) {
        auto next_state = env.get_next_state(state, uci);
        int val = evaluate_mate(env, next_state, depth - 1);
        if (val == -1) {
            return 1;
        }
        if (val == 0) {
            all_lose = false;
        }
    }
    return all_lose ? -1 : 0;
}

std::pair<std::vector<float>, float> FastMCTS::search(const EnvironmentState& initial_state,
                                    float temperature,
                                    bool use_asbp)
{
    auto start_time = std::chrono::high_resolution_clock::now();
    int expanded_nodes_count = 0;
    last_search_metrics = SearchMetrics();

    std::unordered_set<std::string> unsafe_moves;

    if (mate_search_depth > 0) {
        std::vector<std::string> root_legal = env.get_legal_moves(initial_state);
        std::vector<std::string> safe_moves;
        std::vector<std::string> winning_moves;

        for (const auto& uci : root_legal) {
            auto next_state = env.get_next_state(initial_state, uci);
            int val = evaluate_mate(env, next_state, mate_search_depth - 1);
            if (val == -1) {
                winning_moves.push_back(uci);
            } else if (val != 1) {
                safe_moves.push_back(uci);
            } else {
                unsafe_moves.insert(uci);
            }
        }

        if (!winning_moves.empty()) {
            std::vector<float> action_probs(env.action_size, 0.0f);
            std::string best_uci = winning_moves[0];
            if (env.move_to_idx.count(best_uci)) {
                action_probs[env.move_to_idx.at(best_uci)] = 1.0f;
                std::cout << "MATE FOUND by FastMCTS::search! Playing " << best_uci << " instantly.\n";
                return {action_probs, 1.0f};
            }
        }

        if (safe_moves.empty()) {
            unsafe_moves.clear();
        }
    }

    if (root) {
        if (root->state.state.position_hash != initial_state.state.position_hash) {
            std::unique_ptr<MCTSNode> new_root = nullptr;
            for (auto& [act, child] : root->children) {
                if (child->state.state.position_hash == initial_state.state.position_hash) {
                    new_root = std::move(child);
                    break;
                }
            }
            if (!new_root) {
                for (auto& [act, child] : root->children) {
                    for (auto& [g_act, g_child] : child->children) {
                        if (g_child->state.state.position_hash == initial_state.state.position_hash) {
                            new_root = std::move(g_child);
                            break;
                        }
                    }
                    if (new_root) break;
                }
            }
            if (new_root) {
                new_root->parent = nullptr;
                root = std::move(new_root);
            } else {
                root = std::make_unique<MCTSNode>(initial_state);
            }
        }
    } else {
        root = std::make_unique<MCTSNode>(initial_state);
    }

    if (!root->is_expanded()) {
        std::vector<std::string> legal_uci = env.get_legal_moves(root->state);
        if (!legal_uci.empty()) {
            auto [masked_probs, nn_value] = nn_forward(root->state, legal_uci);

            for (const auto& uci : legal_uci) {
                auto mi = env.move_to_idx.find(uci);
                if (mi == env.move_to_idx.end()) continue;
                int action_idx = mi->second;
                float prob = masked_probs[action_idx];

                auto next_state = env.get_next_state(root->state, uci);
                auto child = std::make_unique<MCTSNode>(next_state, uci, root.get(), prob);

                root->children[uci] = std::move(child);
            }

            backpropagate(root.get(), nn_value);
        }
    }

    if (root->is_expanded() && !root->noise_added) {
        add_dirichlet_noise(root.get());
        root->noise_added = true;
    }

    int target_searches = this->num_searches;

    int max_tree_depth = 0;
    bool root_unsafe_pruned = false;

    for (int i = 0; i < target_searches; ++i) {
        MCTSNode* node = root.get();
        int depth = 0;

        if (node->is_expanded() && !root_unsafe_pruned && !unsafe_moves.empty()) {
            for (const auto& uci : unsafe_moves) {
                if (node->children.count(uci)) {
                    node->children[uci]->prior_prob = -1000.0f;
                }
            }
            root_unsafe_pruned = true;
        }

        while (node->is_expanded()) {
            node = select_child(node);
            ++depth;
        }
        max_tree_depth = std::max(max_tree_depth, depth);

        std::vector<std::string> legal_uci = env.get_legal_moves(node->state);

        bool is_terminal = false;
        float value = 0.0f;

        if (node->state.state.halfmove_clock >= 100) {
            is_terminal = true; value = 0.0f;
        }
        else if (!is_terminal) {
            uint64_t cur = node->state.state.position_hash;
            int reps = 0;
            for (auto h : node->state.state.position_history)
                if (h == cur) ++reps;
            if (reps >= 3) { is_terminal = true; value = 0.0f; }
        }
        if (!is_terminal) {
            int total = __builtin_popcountll(node->state.pieces.get_occupied_mask());
            if (total == 2) { is_terminal = true; value = 0.0f; }
            else if (total == 3 && (node->state.pieces.bitboards[WN] ||
                                    node->state.pieces.bitboards[BN] ||
                                    node->state.pieces.bitboards[WB] ||
                                    node->state.pieces.bitboards[BB])) {
                is_terminal = true; value = 0.0f;
            }
        }
        if (!is_terminal && legal_uci.empty()) {
            is_terminal = true;
            bool is_white = (node->state.state.turn == 0);
            int king_idx  = is_white ? WK : BK;
            U64 king_bb   = node->state.pieces.bitboards[king_idx];
            int king_sq   = king_bb ? __builtin_ctzll(king_bb) : -1;
            bool in_check = king_sq != -1 &&
                            MoveValidator::is_square_attacked(king_sq, !is_white, node->state.pieces);
            value = in_check ? -1.0f : 0.0f;
        }

        node->is_terminal = is_terminal;

        if (depth == 1 && is_terminal && value == -1.0f) {
            std::vector<float> action_probs(env.action_size, 0.0f);
            int best_idx = env.move_to_idx.at(node->action_uci);
            action_probs[best_idx] = 1.0f;
            return {action_probs, 1.0f};
        }

        if (!is_terminal) {
            auto [masked_probs, nn_value] = nn_forward(node->state, legal_uci);
            value = nn_value;


            for (const auto& uci : legal_uci) {
                auto mi = env.move_to_idx.find(uci);
                if (mi == env.move_to_idx.end()) continue;
                int action_idx = mi->second;
                float prob       = masked_probs[action_idx];
                auto  next_state = env.get_next_state(node->state, uci);
                auto child = std::make_unique<MCTSNode>(next_state, uci, node, prob);

                node->children[uci] = std::move(child);
            }

            expanded_nodes_count++;


            if (node == root.get() && !node->noise_added) {
                add_dirichlet_noise(node);
                node->noise_added = true;
            }
        }

        backpropagate(node, value);
    }

    last_max_depth = max_tree_depth;

    std::vector<float> action_probs(env.action_size, 0.0f);

    if (temperature < 0.01f) {
        int best_visits = -1;
        std::string best_act = "";
        for (const auto& [act, child] : root->children) {
            if (unsafe_moves.count(act)) continue;
            if (child->visit_count > best_visits) {
                best_visits = child->visit_count;
                best_act = act;
            }
        }
        if (!best_act.empty()) action_probs[env.move_to_idx.at(best_act)] = 1.0f;
    } else {
        float sum = 0.0f;
        for (const auto& [act, child] : root->children) {
            if (unsafe_moves.count(act)) continue;
            if (env.move_to_idx.count(act)) {
                int aidx = env.move_to_idx.at(act);
                action_probs[aidx] = std::pow(child->visit_count, 1.0f / temperature);
                sum += action_probs[aidx];
            }
        }
        if (sum > 0.0f) {
            for (auto& p : action_probs) p /= sum;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    float search_time_ms = std::chrono::duration<float, std::milli>(end_time - start_time).count();

    last_search_metrics.search_ms = search_time_ms;
    last_search_metrics.searches_done = target_searches;
    last_search_metrics.nodes_expanded = expanded_nodes_count;
    iteration_metrics.accumulate(last_search_metrics);

    return {action_probs, root->value()};
}

std::tuple<std::vector<std::string>, std::vector<std::vector<float>>, std::vector<float>, float>
FastMCTS::search_trajectory(
    const EnvironmentState& initial_state,
    int total_budget,
    const std::vector<int>& checkpoints,
    float temperature)
{
    std::vector<int> sorted_ckpts = checkpoints;
    if (sorted_ckpts.empty()) {
        sorted_ckpts = {total_budget > 0 ? total_budget : num_searches};
    }
    std::sort(sorted_ckpts.begin(), sorted_ckpts.end());

    int target_searches = total_budget > 0 ? total_budget : num_searches;
    int expanded_nodes_count = 0;
    last_search_metrics = SearchMetrics();
    auto start_time = std::chrono::high_resolution_clock::now();

    root = std::make_unique<MCTSNode>(initial_state);

    if (!root->is_expanded()) {
        std::vector<std::string> legal_uci = env.get_legal_moves(root->state);
        if (!legal_uci.empty()) {
            auto [masked_probs, nn_value] = nn_forward(root->state, legal_uci);
            root->value_sum = nn_value;
            for (const auto& uci : legal_uci) {
                auto mi = env.move_to_idx.find(uci);
                if (mi == env.move_to_idx.end()) continue;
                int action_idx = mi->second;
                float prob = masked_probs[action_idx];
                auto next_state = env.get_next_state(root->state, uci);
                auto child = std::make_unique<MCTSNode>(next_state, uci, root.get(), prob);
                root->children[uci] = std::move(child);
            }
            expanded_nodes_count++;
            if (!root->noise_added) {
                add_dirichlet_noise(root.get());
                root->noise_added = true;
            }
        }
    }

    std::vector<std::string> trajectory_moves;
    std::vector<std::vector<float>> trajectory_policies;
    size_t next_ckpt_idx = 0;
    int max_tree_depth = 0;

    for (int search_iter = 1; search_iter <= target_searches; ++search_iter) {
        MCTSNode* node = root.get();
        int depth = 0;

        while (node->is_expanded()) {
            node = select_child(node);
            ++depth;
        }
        max_tree_depth = std::max(max_tree_depth, depth);

        std::vector<std::string> legal_uci = env.get_legal_moves(node->state);
        bool is_terminal = false;
        float value = 0.0f;

        if (node->state.state.halfmove_clock >= 100) {
            is_terminal = true; value = 0.0f;
        } else if (node->state.state.position_history.size() >= 3) {
            uint64_t cur = node->state.state.position_hash;
            int reps = 0;
            for (auto h : node->state.state.position_history) if (h == cur) ++reps;
            if (reps >= 3) { is_terminal = true; value = 0.0f; }
        }
        if (!is_terminal) {
            int total = __builtin_popcountll(node->state.pieces.get_occupied_mask());
            if (total == 2) { is_terminal = true; value = 0.0f; }
            else if (total == 3 && (node->state.pieces.bitboards[WN] || node->state.pieces.bitboards[BN] || node->state.pieces.bitboards[WB] || node->state.pieces.bitboards[BB])) {
                is_terminal = true; value = 0.0f;
            }
        }
        if (!is_terminal && legal_uci.empty()) {
            is_terminal = true;
            bool is_white = (node->state.state.turn == 0);
            int king_idx = is_white ? WK : BK;
            U64 king_bb = node->state.pieces.bitboards[king_idx];
            int king_sq = king_bb ? __builtin_ctzll(king_bb) : -1;
            bool in_check = king_sq != -1 && MoveValidator::is_square_attacked(king_sq, !is_white, node->state.pieces);
            value = in_check ? -1.0f : 0.0f;
        }
        node->is_terminal = is_terminal;

        if (!is_terminal) {
            auto [masked_probs, nn_value] = nn_forward(node->state, legal_uci);
            value = nn_value;
            for (const auto& uci : legal_uci) {
                auto mi = env.move_to_idx.find(uci);
                if (mi == env.move_to_idx.end()) continue;
                int action_idx = mi->second;
                float prob = masked_probs[action_idx];
                auto next_state = env.get_next_state(node->state, uci);
                auto child = std::make_unique<MCTSNode>(next_state, uci, node, prob);
                node->children[uci] = std::move(child);
            }
            expanded_nodes_count++;
            if (node == root.get() && !node->noise_added) {
                add_dirichlet_noise(node);
                node->noise_added = true;
            }
        }

        backpropagate(node, value);

        while (next_ckpt_idx < sorted_ckpts.size() && search_iter >= sorted_ckpts[next_ckpt_idx]) {
            int best_v = -1;
            std::string best_act = "";
            std::vector<float> ckpt_policy(env.action_size, 0.0f);
            float sum_v = 0.0f;
            for (const auto& [act, child] : root->children) {
                if (child->visit_count > best_v) {
                    best_v = child->visit_count;
                    best_act = act;
                }
                if (env.move_to_idx.count(act)) {
                    int aidx = env.move_to_idx.at(act);
                    ckpt_policy[aidx] = (float)child->visit_count;
                    sum_v += (float)child->visit_count;
                }
            }
            if (sum_v > 0.0f) {
                for (auto& p : ckpt_policy) p /= sum_v;
            }
            trajectory_moves.push_back(best_act);
            trajectory_policies.push_back(std::move(ckpt_policy));
            next_ckpt_idx++;
        }
    }

    while (trajectory_moves.size() < sorted_ckpts.size()) {
        int best_v = -1;
        std::string best_act = "";
        std::vector<float> ckpt_policy(env.action_size, 0.0f);
        float sum_v = 0.0f;
        for (const auto& [act, child] : root->children) {
            if (child->visit_count > best_v) {
                best_v = child->visit_count;
                best_act = act;
            }
            if (env.move_to_idx.count(act)) {
                int aidx = env.move_to_idx.at(act);
                ckpt_policy[aidx] = (float)child->visit_count;
                sum_v += (float)child->visit_count;
            }
        }
        if (sum_v > 0.0f) {
            for (auto& p : ckpt_policy) p /= sum_v;
        }
        trajectory_moves.push_back(best_act);
        trajectory_policies.push_back(std::move(ckpt_policy));
    }

    last_max_depth = max_tree_depth;

    std::vector<float> action_probs(env.action_size, 0.0f);
    if (temperature < 0.01f) {
        int best_visits = -1;
        std::string best_act = "";
        for (const auto& [act, child] : root->children) {
            if (child->visit_count > best_visits) {
                best_visits = child->visit_count;
                best_act = act;
            }
        }
        if (!best_act.empty()) action_probs[env.move_to_idx.at(best_act)] = 1.0f;
    } else {
        float sum = 0.0f;
        for (const auto& [act, child] : root->children) {
            if (env.move_to_idx.count(act)) {
                int aidx = env.move_to_idx.at(act);
                action_probs[aidx] = std::pow(child->visit_count, 1.0f / temperature);
                sum += action_probs[aidx];
            }
        }
        if (sum > 0.0f) {
            for (auto& p : action_probs) p /= sum;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    float search_time_ms = std::chrono::duration<float, std::milli>(end_time - start_time).count();
    last_search_metrics.search_ms = search_time_ms;
    last_search_metrics.searches_done = target_searches;
    last_search_metrics.nodes_expanded = expanded_nodes_count;
    iteration_metrics.accumulate(last_search_metrics);

    return std::make_tuple(trajectory_moves, trajectory_policies, action_probs, root->value());
}

MCTSNode* FastMCTS::select_child(MCTSNode* node) {
    float best = -std::numeric_limits<float>::infinity();
    MCTSNode* best_child = nullptr;
    for (const auto& [key, child] : node->children) {
        float score = ucb_score(node, child.get());
        if (score > best || best_child == nullptr) { best = score; best_child = child.get(); }
    }
    return best_child;
}

float FastMCTS::ucb_score(MCTSNode* parent, MCTSNode* child) {
    if (child->visit_count > 0 && child->is_terminal && child->value() <= -0.99f) {
        return 1e9f;
    }
    if (child->visit_count > 0 && child->is_terminal && child->value() >= 0.99f) {
        return -1e9f;
    }

    float q_value;
    if (child->visit_count > 0) {
        q_value = -child->value();
    } else {
        q_value = parent->value();
    }

    constexpr float c_base = 19652.0f;
    float dynamic_c = std::log(((float)parent->visit_count + c_base + 1.0f) / c_base) + c_puct;

    float prior = dynamic_c * child->prior_prob
                * std::sqrt((float)parent->visit_count)
                / (1.0f + child->visit_count);
    return q_value + prior;
}

void FastMCTS::backpropagate(MCTSNode* node, float value) {
    while (node) {
        node->value_sum  += value;
        node->visit_count += 1;
        value  = -value;
        node   = node->parent;
    }
}

std::pair<std::vector<std::vector<float>>, std::vector<float>> FastMCTS::search_batch(
    const std::vector<EnvironmentState>& states,
    float temperature,
    bool use_asbp,
    int n_workers)
{
    size_t n_states = states.size();
    if (n_states == 0) return {};

    int actual_workers = std::max(1, std::min((int)n_states, n_workers));
    if (actual_workers == 1) {
        std::vector<std::vector<float>> pi_results(n_states);
        std::vector<float> val_results(n_states);
        for (size_t i = 0; i < n_states; ++i) {
            auto res = this->search(states[i], temperature, use_asbp);
            pi_results[i] = std::move(res.first);
            val_results[i] = res.second;
            this->clear_cache();
        }
        return {pi_results, val_results};
    }

    std::vector<FastMCTS> worker_mcts;
    worker_mcts.reserve(actual_workers);
    for (int w = 0; w < actual_workers; ++w) {
        worker_mcts.push_back(this->clone());
    }

    std::vector<std::vector<float>> pi_results(n_states);
    std::vector<float> val_results(n_states);

    using ResultType = std::pair<size_t, std::pair<std::vector<float>, float>>;
    std::vector<std::future<std::vector<ResultType>>> futures;
    futures.reserve(actual_workers);

    size_t base = n_states / actual_workers;
    size_t extra = n_states % actual_workers;
    size_t start = 0;

    for (int w = 0; w < actual_workers; ++w) {
        size_t count = base + (w < (int)extra ? 1 : 0);
        size_t end = start + count;
        size_t slice_start = start;
        size_t slice_end = end;
        start = end;

        futures.push_back(std::async(std::launch::async,
            [wm = std::move(worker_mcts[w]), &states, slice_start, slice_end, temperature, use_asbp]() mutable {
                std::vector<ResultType> local_results;
                local_results.reserve(slice_end - slice_start);
                wm.clear_cache();
                for (size_t i = slice_start; i < slice_end; ++i) {
                    auto res = wm.search(states[i], temperature, use_asbp);
                    wm.clear_cache();
                    local_results.push_back({i, std::move(res)});
                }
                return local_results;
            }
        ));
    }

    for (auto& f : futures) {
        auto local_res = f.get();
        for (auto& item : local_res) {
            pi_results[item.first] = std::move(item.second.first);
            val_results[item.first] = item.second.second;
        }
    }

    return {pi_results, val_results};
}


