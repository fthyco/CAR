#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "chess_env.h"
#include "self_play_session.h"
#include "../model/rl/mcts_core/mcts.h"

namespace py = pybind11;

PYBIND11_MODULE(fast_core, m) {
    m.doc() = "Fast C++ Core for AlphaZero Chess Engine";

    py::class_<Pieces>(m, "Pieces")
        .def(py::init<>())
        .def("get_piece_at", &Pieces::get_piece_at)
        .def("to_fen", &Pieces::to_fen)
        .def_static("load_from_fen", &Pieces::load_from_fen);

    py::class_<GameState>(m, "GameState")
        .def(py::init<int, int, int, int, int>(), py::arg("turn") = 0, py::arg("castling_rights") = 0b1111, py::arg("en_passant_sq") = -1, py::arg("halfmove_clock") = 0, py::arg("fullmove_number") = 1)
        .def_readwrite("turn", &GameState::turn)
        .def_readwrite("halfmove_clock", &GameState::halfmove_clock)
        .def_readwrite("fullmove_number", &GameState::fullmove_number)
        .def("to_fen", &GameState::to_fen)
        .def_static("load_from_fen", &GameState::load_from_fen);

    py::class_<EnvironmentState>(m, "EnvironmentState")
        .def(py::init<>())
        .def("fen", &EnvironmentState::fen)
        .def_static("load_from_encoded", &EnvironmentState::load_from_encoded)
        .def_readwrite("pieces", &EnvironmentState::pieces)
        .def_readwrite("state", &EnvironmentState::state);

    py::class_<ChessEnv>(m, "ChessEnv")
        .def(py::init<>())
        .def("get_initial_state", &ChessEnv::get_initial_state)
        .def("get_state_from_fen", &ChessEnv::get_state_from_fen)
        .def("get_next_state", &ChessEnv::get_next_state)
        .def("get_valid_moves", &ChessEnv::get_valid_moves_mask)
        .def("get_legal_moves", &ChessEnv::get_legal_moves)
        .def("get_value_and_terminated", &ChessEnv::get_value_and_terminated)
        .def("get_encoded_state", [](ChessEnv& self, const EnvironmentState& env_state) {
            auto flat = self.get_encoded_state(env_state);
            return flat;
        })
        .def_readonly("action_size", &ChessEnv::action_size)
        .def_readonly("move_to_idx", &ChessEnv::move_to_idx)
        .def_readonly("idx_to_move", &ChessEnv::idx_to_move);

    py::class_<FastMCTS>(m, "FastMCTS")
        .def(py::init<const std::string&, bool, int, float, float, float, int>(),
             py::arg("model_path"),
             py::arg("use_cuda") = false,
             py::arg("searches") = 100,
             py::arg("puct") = 1.25f,
             py::arg("d_alpha") = 0.3f,
             py::arg("d_eps") = 0.25f,
             py::arg("mate_search_depth") = 0)
        .def("search",
             [](FastMCTS& self, const EnvironmentState& state, float temp, bool use_asbp) {
                 py::gil_scoped_release release;
                 return self.search(state, temp, use_asbp).first;
             },
             py::arg("initial_state"),
             py::arg("temperature") = 1.0f,
             py::arg("use_asbp") = true,
             "Run single MCTS search on state, returning only action probabilities.")
        .def("search_with_value",
             &FastMCTS::search,
             py::arg("initial_state"),
             py::arg("temperature") = 1.0f,
             py::arg("use_asbp") = true,
             py::call_guard<py::gil_scoped_release>(),
             "Run single MCTS search on state, returning (probabilities, value).")
        .def("search_trajectory",
             &FastMCTS::search_trajectory,
             py::arg("initial_state"),
             py::arg("total_budget"),
             py::arg("checkpoints"),
             py::arg("temperature") = 1.0f,
             py::call_guard<py::gil_scoped_release>(),
             "Run MCTS recording best moves and visit distributions at checkpoints, returning (trajectory_moves, trajectory_policies, probabilities, value).")
        .def("search_batch",
             &FastMCTS::search_batch,
             py::arg("states"),
             py::arg("temperature") = 1.0f,
             py::arg("use_asbp") = true,
             py::arg("n_workers") = 6,
             py::call_guard<py::gil_scoped_release>(),
             "Run parallel MCTS searches across a batch of states using n_workers threads.")
        .def("clone", &FastMCTS::clone, "Clone FastMCTS instance.")
        .def("clear_cache", &FastMCTS::clear_cache)
        .def_readonly("last_max_depth", &FastMCTS::last_max_depth)
        .def_readwrite("num_searches", &FastMCTS::num_searches)
        .def_readwrite("c_puct", &FastMCTS::c_puct)
        .def_readwrite("dirichlet_alpha", &FastMCTS::dirichlet_alpha)
        .def_readwrite("dirichlet_epsilon", &FastMCTS::dirichlet_epsilon)
        .def_readwrite("mate_search_depth", &FastMCTS::mate_search_depth);

    py::class_<SearchMetrics>(m, "SearchMetrics")
        .def_readonly("search_ms", &SearchMetrics::search_ms)
        .def_readonly("searches_done", &SearchMetrics::searches_done)
        .def_readonly("nodes_expanded", &SearchMetrics::nodes_expanded);

    py::class_<IterationMetrics>(m, "IterationMetrics")
        .def("average", &IterationMetrics::average)
        .def_readonly("count", &IterationMetrics::count);

    py::class_<GameRecord>(m, "GameRecord")
        .def(py::init<>())
        .def_property_readonly("states", [](const GameRecord& r) {
            size_t n = r.states.size();
            size_t dim = n > 0 ? r.states[0].size() : 1152;
            py::array_t<float> arr({n, dim});
            auto buf = arr.mutable_unchecked<2>();
            for (size_t i = 0; i < n; i++) {
                for (size_t j = 0; j < dim; j++) {
                    buf(i, j) = r.states[i][j];
                }
            }
            return arr;
        })
        .def_property_readonly("policies", [](const GameRecord& r) {
            size_t n = r.policies.size();
            size_t dim = n > 0 ? r.policies[0].size() : 8064;
            py::array_t<float> arr({n, dim});
            auto buf = arr.mutable_unchecked<2>();
            for (size_t i = 0; i < n; i++) {
                for (size_t j = 0; j < dim; j++) {
                    buf(i, j) = r.policies[i][j];
                }
            }
            return arr;
        })
        .def_readwrite("values",    &GameRecord::values)
        .def_readwrite("outcome",   &GameRecord::outcome)
        .def_readwrite("num_moves", &GameRecord::num_moves)
        .def_readwrite("game_id",   &GameRecord::game_id);

    py::class_<SelfPlaySession>(m, "SelfPlaySession")
        .def(py::init<const std::string&, bool, int, float, float, float, int, int, int>(),
             py::arg("model_path"),
             py::arg("use_cuda")           = false,
             py::arg("searches")           = 200,
             py::arg("c_puct")             = 1.25f,
             py::arg("d_alpha")            = 0.3f,
             py::arg("d_eps")              = 0.25f,
             py::arg("temperature_cutoff") = 30,
             py::arg("n_workers")          = 1,
             py::arg("mate_search_depth")  = 0,
             R"doc(
Create a self-play session.

Args:
    model_path:          Path to a TorchScript (.pt) model file.
    use_cuda:            Run inference on GPU (ROCm or CUDA).
    searches:            MCTS simulations per move.
    c_puct:              PUCT exploration constant.
    d_alpha:             Dirichlet noise alpha.
    d_eps:               Dirichlet noise weight.
    temperature_cutoff:  Moves < cutoff use temp=1.0 (stochastic),
                         moves >= cutoff use temp=0 (greedy).
    n_workers:           Parallel game threads (default 1 = sequential).
                         Recommended: number of physical CPU cores.
)doc")
        .def("run_games",
             &SelfPlaySession::run_games,
             py::arg("num_games"),
             py::call_guard<py::gil_scoped_release>(),
             "Run num_games complete games and return list[GameRecord].")
        .def("update_model",
             &SelfPlaySession::update_model,
             py::arg("new_model_path"),
             "Hot-swap the TorchScript model without recreating the session.")
        .def("set_baseline_searches",
             &SelfPlaySession::set_baseline_searches,
             py::arg("searches"),
             "Update the curriculum baseline searches for the iteration.")
        .def("get_iteration_metrics",
             &SelfPlaySession::get_iteration_metrics,
             "Get iteration metrics.")
        .def("reset_iteration_metrics",
             &SelfPlaySession::reset_iteration_metrics,
             "Reset iteration metrics.");
}
