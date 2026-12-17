/**
 * @file quoridor.h
 * @brief Rules engine for Quoridor (9x9 board), independent of any display.
 *
 * ## Board conventions
 *  - The board is 9x9. A cell index is `row * 9 + column` (0..80); row 0 is the TOP row.
 *  - Player 0 starts at the bottom (row 8, cell 76 = e1) and must reach row 0.
 *    Player 1 starts at the top (row 0, cell 4 = e9) and must reach row 8.
 *    There is no board rotation.
 *  - Walls are placed on an 8x8 grid of "slots" (one bit per slot in a 64-bit bitboard):
 *      - horizontal wall at slot (i, j): between rows i and i+1, covers columns j and j+1;
 *      - vertical wall at slot (i, j): between columns j and j+1, covers rows i and i+1.
 *
 * ## Move encoding (1 byte, see Move)
 * | Value     | Meaning                                              |
 * |-----------|------------------------------------------------------|
 * | 0..80     | pawn move to that cell                               |
 * | 81..144   | horizontal wall, slot (i, j) -> `81 + i * 8 + j`     |
 * | 145..208  | vertical wall,   slot (i, j) -> `145 + i * 8 + j`    |
 *
 * ## State representation
 * State is a 32-byte trivially copyable structure with no dynamic allocation, so the search can
 * copy it millions of times per second.
 */

#pragma once
#include <cstdint>
#include <string>
#include <sstream>
#include <array>
#include <bit>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace quoridor
{
    /// A move encoded on one byte (see the encoding table in the file description).
    using Move = uint8_t;

    constexpr Move H_BASE = 81;    ///< First value of the horizontal wall moves.
    constexpr Move V_BASE = 145;   ///< First value of the vertical wall moves.
	constexpr Move NO_MOVE = 255;  ///< Special value meaning "no move".

    /// Change of cell index when stepping in each direction, indexed by #Dir (N, S, W, E).
    constexpr int DELTA[4] = { -9, 9, -1, 1 };

    /// The four directions a pawn can step in.
    enum Dir
    {
        DirN = 0,   ///< North (towards row 0, the top of the board)
        DirS = 1,   ///< South (towards row 8, the bottom of the board)
        DirW = 2,   ///< West (towards column 0, the left)
        DirE = 3    ///< East (towards column 8, the right)
    };

    /** @brief Tells whether a move is a pawn move (value 0..80). */
    inline bool isPawnMove(Move m) { return m < H_BASE; }

    /** @brief Tells whether a move is a horizontal wall (value 81..144). */
    inline bool isHWall(Move m) { return m >= H_BASE && m < V_BASE; }

    /** @brief Tells whether a move is a vertical wall (value 145..208). */
    inline bool isVWall(Move m) { return m >= V_BASE; }

    /**
     * @brief Returns the slot number (0..63, `row * 8 + column`) of a wall move.
     * @param m A wall move. Passing a pawn move gives a meaningless (negative) value.
     */
    inline int slotOf(Move m)
    {
        if (isHWall(m))
            return m - H_BASE;
        if (isVWall(m))
            return m - V_BASE;
        return -1;
    }

    /** @brief Builds the horizontal wall move placed on a slot (0..63). */
    inline Move hMove(int slot) { return static_cast<Move>(H_BASE + slot); }

    /** @brief Builds the vertical wall move placed on a slot (0..63). */
    inline Move vMove(int slot) { return static_cast<Move>(V_BASE + slot); }

    /**
     * @brief Returns the row a player must reach to win.
     * @param player 0 or 1.
     * @return 0 for player 0 (top row), 8 for player 1 (bottom row).
     */
    inline int goalRow(int player)
    {
		if (player == 0)
			return 0;
		else if (player == 1)
			return 8;
		return -1;
    }


	/**
	 * @brief Counts the number of trailing zero bits in a 64-bit integer.
	 * @param x The integer to count.
	 * @return The number of trailing zeros (0..63). Undefined if x is 0.
	 *
	 * Uses the compiler intrinsic if available, otherwise a simple loop.
	 */
    inline int ctz64(uint64_t x)
    {
        //x != 0
        int index = 0;
        while ((x & 1u) == 0)
        {
            x >>= 1;
            ++index;
        }
        return index;
    }

    /**
     * @brief SplitMix64 pseudo-random number generator (one step).
     *
     * Used only once at start-up to fill the Zobrist tables with random numbers.
     *
     * @param[in,out] x Generator state, advanced by this call.
     * @return The next 64-bit pseudo-random number.
     */
    inline uint64_t splitmix64(uint64_t& x)
    {
        uint64_t z = (x += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    /**
     * @brief Table of random numbers used for Zobrist hashing.
     *
     * One random 64-bit number is associated with each "fact" about a position (a pawn on a cell,
     * a wall on a slot, a wall count, whose turn it is). The hash of a position is the XOR of the
     * numbers of all the facts that are true. Because `a ^ b ^ b == a`, playing a move only needs
     * a few XORs to remove the old facts and add the new ones, instead of recomputing everything.
     *
     * The numbers come from a fixed seed, so hashes are identical from one run to the next.
     */
    struct Zobrist
    {
        /** @brief Fills every table with pseudo-random numbers (fixed seed). */
        Zobrist()
        {
            uint64_t s = 0x51F0A1D5EEDC0DEull;
            for (auto& a : m_Zpawn)
                for (auto& x : a)
                    x = splitmix64(s);
            for (auto& x : m_Zhorizontal)
                x = splitmix64(s);
            for (auto& x : m_Zvertical)
                x = splitmix64(s);
            for (auto& a : m_ZwallsLeft)
                for (auto& x : a)
                    x = splitmix64(s);
            m_Zturn = splitmix64(s);
        }

        std::array<std::array<uint64_t, 81>, 2> m_Zpawn;       ///< [player][cell]: the pawn of that player is on that cell.
        std::array<uint64_t, 64> m_Zhorizontal;                ///< [slot]: a horizontal wall is on that slot.
        std::array<uint64_t, 64> m_Zvertical;                  ///< [slot]: a vertical wall is on that slot.
        std::array<std::array<uint64_t, 11>, 2> m_ZwallsLeft;  ///< [player][count]: that player has `count` walls left (0..10).
        uint64_t m_Zturn;                                      ///< XOR-ed in when player 1 is to move.
    };

    /**
     * @brief Returns the unique shared Zobrist table.
     *
     * The table is created on first use (a function-local static, which is thread-safe in C++11 and later)
     * and is read-only afterwards, so all search threads can use it without any lock.
     */
    inline const Zobrist& zobrist()
    {
        static const Zobrist z;
        return z;
    }

    /**
     * @brief Complete state of a Quoridor game (32 bytes, trivially copyable, no dynamic allocation).
     *
     * It holds everything needed to continue the game: the walls, the pawns, the walls left,
     * the player to move, and the Zobrist hash. Copying a State is as cheap as copying 4 machine words,
     * which is what lets the Monte-Carlo search simulate games at high speed.
     */
    struct State
    {
        /**
         * @brief Tells whether a pawn can move from a cell to its neighbour in a given direction.
         * @param cell Cell index (0..80).
         * @param d    Direction: DirN, DirS, DirW or DirE.
         * @return false if the board edge or a wall blocks the way, true otherwise.
         * @note Pawns are ignored. A wall blocks the connection in both directions.
         */
        bool canStep(int cell, int d) const;

        /**
         * @brief Lists the legal pawn moves of the player to move (steps and jumps).
         * @param[out] out Receives the destination cells; must hold at least 5 entries.
         * @return The number of moves written to @p out.
         */
        int pawnMoves(Move* out) const;

        /**
         * @brief Length of the shortest path from a cell to a goal row (pawns ignored, BFS).
         * @param from Starting cell (0..80).
         * @param goal Target row (0 or 8).
         * @return The number of steps, 0 if already on the goal row, or -1 if unreachable.
         */
        int shortest(int from, int goal) const;

        /**
         * @brief Fills a table with the distance from every cell to a goal row.
         * @param[in]  goal Target row (0 or 8).
         * @param[out] dist Array of at least 81 entries; unreachable cells get the value 100.
         */
        void distMap(int goal, int8_t* dist) const;

        /**
         * @brief Geometry check of a wall placement: free slot, no overlap, no crossing.
         * @param move A wall move.
         * @warning Does not check the walls left nor the "no trapping" rule: use wallLegal().
         */
        bool wallFree(Move move) const;

        /**
         * @brief Complete legality check of a wall move for the player to move.
         *
         * Requires a wall move, at least one wall left, a free placement, and a path to the goal
         * that still exists for BOTH players once the wall is placed.
         */
        bool wallLegal(Move move) const;

        /** @brief Tells whether any move (pawn or wall) is legal for the player to move. */
        bool legal(Move move) const;

        /**
         * @brief Plays a move, updates the Zobrist hash incrementally, and passes the turn.
         * @param move A move that MUST already be legal; it is not checked here, for speed.
         */
        void apply(Move move);

        /**
         * @brief Detects the end of the game.
         * @return 0 if player 0 reached row 0, 1 if player 1 reached row 8, -1 if the game continues.
         */
        int winner() const;

        /** @brief Builds the starting position, with a valid Zobrist key. */
        static State initial();

        /**
         * @brief Recomputes the Zobrist hash from scratch.
         * @note Slow reference only. During a game apply() maintains m_key incrementally.
         */
        uint64_t computeKey() const;

        uint64_t m_horizontalWalls = 0;                   ///< Bitboard of horizontal walls: bit `i * 8 + j` is slot (i, j).
        uint64_t m_verticalWalls = 0;                     ///< Bitboard of vertical walls: bit `i * 8 + j` is slot (i, j).
        uint64_t m_key = 0;                               ///< Zobrist hash of the position, kept up to date by apply().
        std::array<uint8_t, 2> m_position = { 76, 4 };    ///< Cell (0..80) of each pawn. Start: player 0 on e1 (76), player 1 on e9 (4).
        std::array<uint8_t, 2> m_wallsLeft = { 10, 10 };     ///< Walls left for each player (0..10).
        uint8_t m_turn = 0;                               ///< Player to move: 0 or 1.
    };
    static_assert(sizeof(State) == 32, "State must stay compact");

    /**
     * @brief Converts a move to a short text (for debugging and tools), e.g. `e2`, `e3h`, `a8v`.
     * @note Not the referee format (`P x y`, `H x y`, `V x y`).
     */
    std::string moveToString(Move m);

    /**
     * @brief Converts a text move (see moveToString()) back to a Move.
     * @param[in]  s   The text to parse.
     * @param[out] out Receives the move on success.
     * @return true if the syntax is valid. Legality must still be checked with State::legal().
     */
    bool parseMove(std::istringstream& stream, Move& out);

    /** @brief Draws the board as text, with the walls left of each player (debug / console tools). */
    std::string boardToString(const State& s);

    /**
     * @brief Implementation of State::canStep().
     *
     * A horizontal wall at slot (i, j) separates rows i and i+1 for columns j and j+1,
     * so a cell in column c can be blocked by the slot in column c or the slot in column c-1.
     * The same reasoning applies to vertical walls with rows and columns swapped.
     */
    inline bool State::canStep(int cell, int direction) const
    {
        int row = cell / 9, column = cell % 9;
        switch (direction)
        {
			//Checking for walls in each direction, and checking if the cell is at the edge of the board
            case DirN:
            {
                if (row == 0)
                    return false;
                int wallRow = row - 1;  // horizontal walls just above this cell
                if (column < 8 && ((m_horizontalWalls >> (wallRow * 8 + column)) & 1))
                    return false;
                if (column > 0 && ((m_horizontalWalls >> (wallRow * 8 + column - 1)) & 1))
                    return false;
                return true;
            }
            case DirS:
            {
                if (row == 8)
                    return false;
                int wallRow = row;      // horizontal walls just below this cell
                if (column < 8 && ((m_horizontalWalls >> (wallRow * 8 + column)) & 1))
                    return false;
                if (column > 0 && ((m_horizontalWalls >> (wallRow * 8 + column - 1)) & 1))
                    return false;
                return true;
            }
            case DirW:
            {
                if (column == 0)
                    return false;
                int wallColumn = column - 1;  // vertical walls just left of this cell
                if (row < 8 && ((m_verticalWalls >> (row * 8 + wallColumn)) & 1))
                    return false;
                if (row > 0 && ((m_verticalWalls >> ((row - 1) * 8 + wallColumn)) & 1))
                    return false;
                return true;
            }
            case DirE:
            {
                if (column == 8)
                    return false;
                int wallColumn = column;      // vertical walls just right of this cell
                if (row < 8 && ((m_verticalWalls >> (row * 8 + wallColumn)) & 1))
                    return false;
                if (row > 0 && ((m_verticalWalls >> ((row - 1) * 8 + wallColumn)) & 1))
                    return false;
                return true;
            }
        }
        return false;
    }

    /**
     * @brief Implementation of State::apply().
     *
     * Each `m_key ^= ...` removes an old fact or adds a new one:
     *  - pawn move: XOR the old cell and the new cell of the moving pawn;
     *  - wall move: XOR the wall slot, and the old and new wall counter of the player;
     *  - always: XOR the turn marker, then switch the player to move.
     */
    inline void State::apply(Move move)
    {
        const Zobrist& zobristKeys = zobrist();
        int movingPlayer = m_turn;
		//The move is assumed to be legal. No check is done here for speed.
        if (isPawnMove(move))
        {
			//XOR the old cell and the new cell of the moving pawn
            m_key ^= zobristKeys.m_Zpawn[movingPlayer][m_position[movingPlayer]] ^ zobristKeys.m_Zpawn[movingPlayer][move];
			//Update the pawn position with the new move
            m_position[movingPlayer] = move;
        }
        else
        {
			//XOR the wall slot, and the old and new wall counter of the player
            int wallSlot = slotOf(move);
            if (isHWall(move))
            {
				//Update the horizontal wall bitboard and XOR the corresponding Zobrist key
                m_horizontalWalls |= 1ull << wallSlot;
                m_key ^= zobristKeys.m_Zhorizontal[wallSlot];
            }
			//Same for vertical walls
            else
            {
                m_verticalWalls |= 1ull << wallSlot;
                m_key ^= zobristKeys.m_Zvertical[wallSlot];
            }
            m_key ^= zobristKeys.m_ZwallsLeft[movingPlayer][m_wallsLeft[movingPlayer]];   // remove the old wall counter
            --m_wallsLeft[movingPlayer];
            m_key ^= zobristKeys.m_ZwallsLeft[movingPlayer][m_wallsLeft[movingPlayer]];   // add the new wall counter
        }
        m_turn ^= 1;
        m_key ^= zobristKeys.m_Zturn;
    }

    /** @brief Implementation of State::winner(): row 0 reached by player 0, or row 8 by player 1. */
    inline int State::winner() const
    {
        if (m_position[0] < 9)
            return 0;
        if (m_position[1] >= 72)
            return 1;
        return -1;
    }
}  // namespace quoridor