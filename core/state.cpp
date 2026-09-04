#include "state.h"
#include <sstream>
#include <vector>

GameState::GameState(int turn, int castling_rights, int en_passant_sq,
                     int halfmove_clock, int fullmove_number)
    : turn(turn), castling_rights(castling_rights), en_passant_sq(en_passant_sq),
      halfmove_clock(halfmove_clock), fullmove_number(fullmove_number),
      is_in_check(false), has_pending_promotion(false), position_hash(0) {}

GameState GameState::load_from_fen(const std::string& fen) {
    std::istringstream iss(fen);
    std::string board_part, turn_part, castling_part, ep_part, halfmove_str, fullmove_str;
    iss >> board_part >> turn_part >> castling_part >> ep_part >> halfmove_str >> fullmove_str;

    if (turn_part.empty()) return GameState();

    int turn = (turn_part == "w") ? 0 : 1;

    int castling_rights = 0;
    if (castling_part.find('K') != std::string::npos) castling_rights |= 0b1000;
    if (castling_part.find('Q') != std::string::npos) castling_rights |= 0b0100;
    if (castling_part.find('k') != std::string::npos) castling_rights |= 0b0010;
    if (castling_part.find('q') != std::string::npos) castling_rights |= 0b0001;

    int en_passant_sq = -1;
    if (ep_part != "-" && ep_part.length() == 2) {
        int file = ep_part[0] - 'a';
        int rank = ep_part[1] - '1';
        en_passant_sq = rank * 8 + file;
    }

    int halfmove_clock = 0;
    if (!halfmove_str.empty()) {
        try { halfmove_clock = std::stoi(halfmove_str); } catch (...) {}
    }

    int fullmove_number = 1;
    if (!fullmove_str.empty()) {
        try { fullmove_number = std::stoi(fullmove_str); } catch (...) {}
    }

    return GameState(turn, castling_rights, en_passant_sq, halfmove_clock, fullmove_number);
}

std::string GameState::to_fen(const Pieces& pieces) const {
    std::string board_part = pieces.to_fen();
    std::string turn_part = (turn == 0) ? "w" : "b";

    std::string castling_part = "";
    if (castling_rights & 0b1000) castling_part += "K";
    if (castling_rights & 0b0100) castling_part += "Q";
    if (castling_rights & 0b0010) castling_part += "k";
    if (castling_rights & 0b0001) castling_part += "q";
    if (castling_part.empty()) castling_part = "-";

    std::string ep_part = "-";
    if (en_passant_sq != -1) {
        int file = en_passant_sq % 8;
        int rank = en_passant_sq / 8;
        ep_part = std::string(1, 'a' + file) + std::to_string(rank + 1);
    }

    return board_part + " " + turn_part + " " + castling_part + " " + ep_part + " " + std::to_string(halfmove_clock) + " " + std::to_string(fullmove_number);
}

void GameState::change_turn() {
    turn = 1 - turn;
}

void GameState::update_castling_rights(int new_rights) {
    castling_rights = new_rights & 0b1111;
}

void GameState::handle_castling_rights_on_move(int from_sq, int to_sq) {
    if (from_sq == 4 || to_sq == 4) castling_rights &= 0b0011;
    if (from_sq == 60 || to_sq == 60) castling_rights &= 0b1100;

    if (from_sq == 7 || to_sq == 7) castling_rights &= 0b0111;
    if (from_sq == 0 || to_sq == 0) castling_rights &= 0b1011;

    if (from_sq == 63 || to_sq == 63) castling_rights &= 0b1101;
    if (from_sq == 56 || to_sq == 56) castling_rights &= 0b1110;
}

void GameState::set_en_passant(int square) {
    en_passant_sq = square;
}

void GameState::clear_en_passant() {
    en_passant_sq = -1;
}

void GameState::set_check(bool status) {
    is_in_check = status;
}

void GameState::set_promotion() {
    has_pending_promotion = true;
}

void GameState::clear_promotion() {
    has_pending_promotion = false;
}

void GameState::push_to_history() {
    StateSnapshot snap;
    snap.turn = turn;
    snap.castling_rights = castling_rights;
    snap.en_passant_sq = en_passant_sq;
    snap.is_in_check = is_in_check;
    snap.has_promotion = has_pending_promotion;
    history.push_back(snap);
}

bool GameState::pop_from_history() {
    if (history.empty()) return false;
    StateSnapshot snap = history.back();
    history.pop_back();

    turn = snap.turn;
    castling_rights = snap.castling_rights;
    en_passant_sq = snap.en_passant_sq;
    is_in_check = snap.is_in_check;
    has_pending_promotion = snap.has_promotion;
    return true;
}
