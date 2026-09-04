import pytest
from unittest import mock

from observation.evaluation.stockfish import evaluate_vs_stockfish, main

def test_evaluate_vs_stockfish():
    with mock.patch('observation.evaluation.stockfish.Arena') as mock_arena,         mock.patch('observation.evaluation.stockfish.MCTSAgent') as mock_mcts,         mock.patch('observation.evaluation.stockfish.StockfishAgent') as mock_sf:

        mock_arena_inst = mock.MagicMock()
        mock_arena.return_value = mock_arena_inst
        mock_arena_inst.play_match.return_value = {
            "wins": 10.0,
            "draws": 5.0,
            "losses": 5.0
        }

        res = evaluate_vs_stockfish("dummy.pt", num_games=20)
        assert res["wins"] == 10.0
        assert res["draws"] == 5.0
        assert res["losses"] == 5.0
        assert res["score"] == (10.0 + 2.5) / 20
        assert res["win_rate"] == 0.5
        assert res["draw_rate"] == 0.25
        assert res["loss_rate"] == 0.25

def test_evaluate_vs_stockfish_not_found():
    with mock.patch('observation.evaluation.stockfish.StockfishAgent', side_effect=FileNotFoundError),         mock.patch('observation.evaluation.stockfish.MCTSAgent'):
        res = evaluate_vs_stockfish("dummy.pt")
        assert res == {}

def test_evaluate_vs_stockfish_exception():
    with mock.patch('observation.evaluation.stockfish.StockfishAgent', side_effect=Exception),         mock.patch('observation.evaluation.stockfish.MCTSAgent'):
        res = evaluate_vs_stockfish("dummy.pt")
        assert res == {}

@mock.patch('observation.evaluation.stockfish.evaluate_vs_stockfish')
@mock.patch('sys.argv', ['stockfish.py', '--model', 'dummy.pt', '--games', '10'])
def test_main(mock_eval):
    mock_eval.return_value = {"wins": 10}
    main()
    mock_eval.assert_called_once()
