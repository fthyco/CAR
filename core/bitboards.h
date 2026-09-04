#pragma once

#include <vector>
#include <string>
#include <cstdint>

typedef uint64_t U64;

enum PieceType {
    WP = 0, WN, WB, WR, WQ, WK,
    BP = 6, BN, BB, BR, BQ, BK
};

class Pieces {
public:
    U64 bitboards[12];

    Pieces();
    Pieces(const std::vector<U64>& custom_layout);

    void set_piece(int piece_idx, int square);
    void clear_piece(int piece_idx, int square);
    void move_piece(int piece_idx, int from_square, int to_square);
    int get_piece_at(int square) const;

    U64 get_white_mask() const;
    U64 get_black_mask() const;
    U64 get_occupied_mask() const;
    U64 get_empty_mask() const;

    static Pieces load_from_fen(const std::string& fen);
    std::string to_fen() const;
};
