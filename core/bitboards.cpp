#include "bitboards.h"
#include <sstream>
#include <cctype>

Pieces::Pieces() {
    bitboards[0] = 0x000000000000FF00ULL;
    bitboards[1] = 0x0000000000000042ULL;
    bitboards[2] = 0x0000000000000024ULL;
    bitboards[3] = 0x0000000000000081ULL;
    bitboards[4] = 0x0000000000000008ULL;
    bitboards[5] = 0x0000000000000010ULL;
    bitboards[6] = 0x00FF000000000000ULL;
    bitboards[7] = 0x4200000000000000ULL;
    bitboards[8] = 0x2400000000000000ULL;
    bitboards[9] = 0x8100000000000000ULL;
    bitboards[10] = 0x0800000000000000ULL;
    bitboards[11] = 0x1000000000000000ULL;
}

Pieces::Pieces(const std::vector<U64>& custom_layout) {
    if (custom_layout.size() == 12) {
        for (int i = 0; i < 12; ++i) {
            bitboards[i] = custom_layout[i];
        }
    } else {
        for (int i = 0; i < 12; ++i) {
            bitboards[i] = 0;
        }
    }
}

void Pieces::set_piece(int piece_idx, int square) {
    bitboards[piece_idx] |= (1ULL << square);
}

void Pieces::clear_piece(int piece_idx, int square) {
    bitboards[piece_idx] &= ~(1ULL << square);
}

void Pieces::move_piece(int piece_idx, int from_square, int to_square) {
    clear_piece(piece_idx, from_square);
    set_piece(piece_idx, to_square);
}

int Pieces::get_piece_at(int square) const {
    for (int piece_idx = 0; piece_idx < 12; ++piece_idx) {
        if ((bitboards[piece_idx] >> square) & 1) {
            return piece_idx;
        }
    }
    return -1;
}

U64 Pieces::get_white_mask() const {
    U64 mask = 0;
    for (int i = WP; i <= WK; ++i) {
        mask |= bitboards[i];
    }
    return mask;
}

U64 Pieces::get_black_mask() const {
    U64 mask = 0;
    for (int i = BP; i <= BK; ++i) {
        mask |= bitboards[i];
    }
    return mask;
}

U64 Pieces::get_occupied_mask() const {
    return get_white_mask() | get_black_mask();
}

U64 Pieces::get_empty_mask() const {
    return ~get_occupied_mask();
}

Pieces Pieces::load_from_fen(const std::string& fen) {
    Pieces pieces(std::vector<U64>(12, 0ULL));
    std::string board_part = fen.substr(0, fen.find(' '));

    int rank = 7;
    int file = 0;
    for (char c : board_part) {
        if (c == '/') {
            rank--;
            file = 0;
        } else if (isdigit(c)) {
            file += (c - '0');
        } else {
            int sq = rank * 8 + file;
            int piece_idx = -1;
            switch (c) {
                case 'P': piece_idx = 0; break;
                case 'N': piece_idx = 1; break;
                case 'B': piece_idx = 2; break;
                case 'R': piece_idx = 3; break;
                case 'Q': piece_idx = 4; break;
                case 'K': piece_idx = 5; break;
                case 'p': piece_idx = 6; break;
                case 'n': piece_idx = 7; break;
                case 'b': piece_idx = 8; break;
                case 'r': piece_idx = 9; break;
                case 'q': piece_idx = 10; break;
                case 'k': piece_idx = 11; break;
            }
            if (piece_idx != -1) {
                pieces.set_piece(piece_idx, sq);
            }
            file++;
        }
    }
    return pieces;
}

std::string Pieces::to_fen() const {
    const char* idx_to_char = "PNBRQKpnbrqk";
    std::string fen_rows[8];
    for (int rank = 7; rank >= 0; --rank) {
        int empty_count = 0;
        std::string row_str = "";
        for (int file = 0; file < 8; ++file) {
            int sq = rank * 8 + file;
            int piece_idx = get_piece_at(sq);
            if (piece_idx == -1) {
                empty_count++;
            } else {
                if (empty_count > 0) {
                    row_str += std::to_string(empty_count);
                    empty_count = 0;
                }
                row_str += idx_to_char[piece_idx];
            }
        }
        if (empty_count > 0) {
            row_str += std::to_string(empty_count);
        }
        fen_rows[7 - rank] = row_str;
    }

    std::string fen = "";
    for (int i = 0; i < 8; ++i) {
        fen += fen_rows[i];
        if (i < 7) fen += "/";
    }
    return fen;
}
