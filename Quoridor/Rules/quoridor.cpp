/**
 * @file quoridor.cpp
 * @brief Implementation of the Quoridor rules engine (see quoridor.h).
 *
 * Board conventions used throughout this file:
 *  - The board is 9x9. A cell index is `row * 9 + column` (0..80); row 0 is the TOP row.
 *  - Player 0 starts at the bottom (row 8) and must reach row 0.
 *    Player 1 starts at the top (row 0) and must reach row 8.
 *  - Walls live on an 8x8 grid of "slots", stored as one bit per slot in two 64-bit bitboards.
 *    A horizontal wall at slot (r, c) lies between rows r and r+1 and covers columns c and c+1.
 *    A vertical wall at slot (r, c) lies between columns c and c+1 and covers rows r and r+1.
 */

#include "quoridor.h"

#include <cstring>

namespace quoridor
{

    /**
     * @brief Builds the starting position of a game.
     *
     * Both pawns are on their start cell (player 0 on e1, player 1 on e9), each player has
     * 10 walls, no wall is on the board, and player 0 plays first. The Zobrist key is computed
     * so that it is valid from the very first move.
     *
     * @return The initial game state.
     */
    State State::initial()
    {
        State state;
        state.m_key = state.computeKey();
        return state;
    }

    /**
     * @brief Recomputes the Zobrist hash of the position from scratch.
     *
     * The hash is the XOR of one random 64-bit number per fact that is true in the position:
     * the cell of each pawn, the number of walls left of each player, every wall on the board,
     * and which player is to move.
     *
     * @note During a game the hash is NOT recomputed with this function: apply() updates
     *       State::m_key incrementally in O(1). This function is the slow reference used
     *       to initialize the key and to check, in tests, that the incremental update is correct.
     *
     * @return The 64-bit Zobrist hash of the current state.
     */
    uint64_t State::computeKey() const
    {
        const Zobrist& zobristKeys = zobrist();
        uint64_t computedKey = zobristKeys.m_pawn[0][m_position[0]] ^ zobristKeys.m_pawn[1][m_position[1]]
            ^ zobristKeys.m_wallsLeft[0][m_wallsL[0]] ^ zobristKeys.m_wallsLeft[1][m_wallsL[1]];

        // Walk through every set bit of the wall bitboards (lowest bit first).
        // `remaining &= remaining - 1` clears the lowest set bit at each iteration.
        for (uint64_t remainingWalls = m_horizontalWalls; remainingWalls; remainingWalls &= remainingWalls - 1)
            computedKey ^= zobristKeys.m_horizontal[ctz64(remainingWalls)];
        for (uint64_t remainingWalls = m_verticalWalls; remainingWalls; remainingWalls &= remainingWalls - 1)
            computedKey ^= zobristKeys.m_vertical[ctz64(remainingWalls)];
        if (m_turn)
            computedKey ^= zobristKeys.m_turn;
        return computedKey;
    }

    /**
     * @brief Lists the legal pawn moves of the player to move.
     *
     * Rules applied, for each of the 4 directions (north, south, west, east):
     *  1. A plain step to the neighbouring cell, if no wall or board edge is in the way
     *     and the opponent is not standing there.
     *  2. If the opponent stands on that neighbouring cell:
     *     - **straight jump** over the opponent, if nothing blocks the cell behind it;
     *     - otherwise **diagonal jumps** to the two cells beside the opponent
     *       (left/right when moving vertically, up/down when moving horizontally),
     *       each one only if no wall or edge blocks it.
     *
     * @param[out] outMoves Array receiving the destination cells (as Move values 0..80).
     *                      It must have room for at least 5 entries.
     * @return The number of moves written to @p outMoves (never more than 5).
     */
    int State::pawnMoves(Move* outMoves) const
    {
        int moveCount = 0;
        int currentPlayerCell = m_position[m_turn];
        int opponentCell = m_position[m_turn ^ 1];

        for (int direction = 0; direction < 4; ++direction)
        {
            if (!canStep(currentPlayerCell, direction))
                continue;
            int targetCell = currentPlayerCell + DELTA[direction];

            if (targetCell != opponentCell)  // plain step: the target cell is free
            {
                outMoves[moveCount++] = (Move)targetCell;
                continue;
            }
            if (canStep(opponentCell, direction))  // straight jump over the opponent
            {
                outMoves[moveCount++] = (Move)(opponentCell + DELTA[direction]);
            }
            else  // blocked behind the opponent: diagonal jumps to its left/right (or up/down)
            {
                int sideDirectionA = direction < 2 ? DirW : DirN;
                int sideDirectionB = direction < 2 ? DirE : DirS;
                if (canStep(opponentCell, sideDirectionA))
                    outMoves[moveCount++] = (Move)(opponentCell + DELTA[sideDirectionA]);
                if (canStep(opponentCell, sideDirectionB))
                    outMoves[moveCount++] = (Move)(opponentCell + DELTA[sideDirectionB]);
            }
        }
        return moveCount;
    }

    /**
     * @brief Computes the length of the shortest path from a cell to a goal row.
     *
     * Uses a breadth-first search (BFS) over the cell graph: two neighbouring cells are
     * connected unless a wall or the board edge separates them. Pawns are ignored, because a
     * pawn can always be jumped over or walked around, so they never decide whether a path exists.
     *
     * The "already visited" set is stored in two 64-bit words (cells 0..63 and cells 64..80)
     * instead of a bool array: it is faster to clear and keeps everything in registers.
     *
     * @param startCell Starting cell (0..80).
     * @param goalRow   Target row (0 or 8). Reaching any cell of that row ends the search.
     * @return The number of steps of the shortest path, 0 if @p startCell is already on the goal row,
     *         or -1 if the goal row cannot be reached.
     *
     * @note This function is what makes a wall illegal when it returns -1 for a player
     *       (see wallLegal()). Cost: at most 81 cells visited.
     */
    int State::shortest(int startCell, int goalRow) const
    {
        if (startCell / 9 == goalRow)
            return 0;
        uint8_t bfsQueue[81];             // cells waiting to be explored, in discovery order
        uint8_t stepsFromStart[81];       // distance of each discovered cell from startCell
        int queueHead = 0;                // next cell to explore
        int queueTail = 0;                // next free slot in the queue
        uint64_t visitedCells0To63 = 0;   // one bit per visited cell, cells 0..63
        uint64_t visitedCells64To80 = 0;  // one bit per visited cell, cells 64..80
        if (startCell < 64)
            visitedCells0To63 |= 1ull << startCell;
        else
            visitedCells64To80 |= 1ull << (startCell - 64);

        stepsFromStart[startCell] = 0;
        bfsQueue[queueTail++] = (uint8_t)startCell;

        while (queueHead < queueTail)
        {
            int currentCell = bfsQueue[queueHead++];
            for (int direction = 0; direction < 4; ++direction)
            {
                if (!canStep(currentCell, direction))
                    continue;

                int neighborCell = currentCell + DELTA[direction];
                bool alreadyVisited;
                if (neighborCell < 64)
                    alreadyVisited = ((visitedCells0To63 >> neighborCell) & 1) != 0;
                else
                    alreadyVisited = ((visitedCells64To80 >> (neighborCell - 64)) & 1) != 0;

                if (alreadyVisited)
                    continue;
                if (neighborCell / 9 == goalRow)
                    return stepsFromStart[currentCell] + 1;
                if (neighborCell < 64)
                    visitedCells0To63 |= 1ull << neighborCell;
                else
                    visitedCells64To80 |= 1ull << (neighborCell - 64);
                stepsFromStart[neighborCell] = (uint8_t)(stepsFromStart[currentCell] + 1);
                bfsQueue[queueTail++] = (uint8_t)neighborCell;
            }
        }
        return -1;
    }

    /**
     * @brief Fills a table with the distance from every cell to a goal row.
     *
     * Runs one multi-source BFS that starts from all 9 cells of the goal row at once
     * (distance 0) and spreads outwards. Because a wall blocks a connection in both directions,
     * walking "from the goal to the cell" gives the same distances as walking "from the cell to the goal".
     *
     * One call gives the distance of all 81 cells, which is much cheaper than calling
     * shortest() 81 times. The search uses it to move a pawn along a shortest path.
     *
     * @param[in]  goalRow      Target row (0 or 8).
     * @param[out] outDistances Array of at least 81 entries, indexed by cell (row * 9 + column).
     *                          Cells that cannot reach the goal row are set to 100.
     */
    void State::distMap(int goalRow, int8_t* outDistances) const
    {
        std::memset(outDistances, 100, 81);
        uint8_t bfsQueue[81];
        int queueHead = 0;
        int queueTail = 0;
        for (int column = 0; column < 9; ++column)
        {
            int goalCell = goalRow * 9 + column;
            outDistances[goalCell] = 0;
            bfsQueue[queueTail++] = (uint8_t)goalCell;
        }
        while (queueHead < queueTail)
        {
            int currentCell = bfsQueue[queueHead++];
            for (int direction = 0; direction < 4; ++direction)
            {
                if (!canStep(currentCell, direction))
                    continue;  // an edge is blocked in both directions or in none
                int neighborCell = currentCell + DELTA[direction];
                if (outDistances[neighborCell] != 100)
                    continue;
                outDistances[neighborCell] = (int8_t)(outDistances[currentCell] + 1);
                bfsQueue[queueTail++] = (uint8_t)neighborCell;
            }
        }
    }

    /**
     * @brief Checks the geometry of a wall placement only.
     *
     * A wall can be placed only if:
     *  - its slot is not already used by a wall of the same orientation;
     *  - it does not cross a wall of the other orientation at the same slot (the two walls
     *    would form a "+" sign);
     *  - it does not overlap a neighbouring wall of the same orientation (each wall is 2 cells long,
     *    so two walls on adjacent slots would share one cell of length).
     *
     * @param wallMove A wall move (horizontal or vertical, value 81..208).
     * @return true if the placement is geometrically possible, false otherwise.
     *
     * @warning This does NOT check that the player still has walls left, nor that both players keep
     *          a path to their goal. Use wallLegal() for the complete rule.
     */
    bool State::wallFree(Move wallMove) const
    {
        int wallSlot = slotOf(wallMove);
        int slotRow = wallSlot >> 3;
        int slotColumn = wallSlot & 7;
        auto isBitSet = [](uint64_t walls, int row, int column)
            { 
                return (walls >> (row * 8 + column)) & 1;
            };

        if (isHWall(wallMove))
        {
            if (isBitSet(m_horizontalWalls, slotRow, slotColumn) || isBitSet(m_verticalWalls, slotRow, slotColumn))
                return false;                 // same slot or crossing
            if (slotColumn > 0 && isBitSet(m_horizontalWalls, slotRow, slotColumn - 1))
                return false;                 // overlaps on the left
            if (slotColumn < 7 && isBitSet(m_horizontalWalls, slotRow, slotColumn + 1))
                return false;                 // overlaps on the right
        }
        else
        {
            if (isBitSet(m_verticalWalls, slotRow, slotColumn) || isBitSet(m_horizontalWalls, slotRow, slotColumn))
                return false;                // same slot or crossing
            if (slotRow > 0 && isBitSet(m_verticalWalls, slotRow - 1, slotColumn))
                return false;                // overlaps above
            if (slotRow < 7 && isBitSet(m_verticalWalls, slotRow + 1, slotColumn))
                return false;                // overlaps below
        }
        return true;
    }

    /**
     * @brief Tells whether the player to move may legally place a wall.
     *
     * A wall move is legal when ALL of these hold:
     *  1. it is really a wall move (value 81..208, not a pawn move);
     *  2. the player to move still has at least one wall;
     *  3. its placement is geometrically free (see wallFree());
     *  4. after placing it, BOTH players still have a path to their goal row
     *     (the "no trapping" rule). This is checked by placing the wall on a copy of the state
     *     and running shortest() for each pawn.
     *
     * @param wallMove The wall move to test.
     * @return true if the wall may be placed, false otherwise.
     *
     * @note This is the most expensive rule check (two BFS). The tree search therefore calls it
     *       only for walls near the pawns.
     */
    bool State::wallLegal(Move wallMove) const
    {
        if (isPawnMove(wallMove) || wallMove > 208)
            return false;
        if (m_wallsL[m_turn] == 0 || !wallFree(wallMove))
            return false;
        State stateWithWall = *this;
        if (isHWall(wallMove))
            stateWithWall.m_horizontalWalls |= 1ull << slotOf(wallMove);
        else
            stateWithWall.m_verticalWalls |= 1ull << slotOf(wallMove);

        return stateWithWall.shortest(m_position[0], goalRow(0)) >= 0 && stateWithWall.shortest(m_position[1], goalRow(1)) >= 0;
    }

    /**
     * @brief Tells whether a move (pawn move or wall) is legal for the player to move.
     *
     * - Values above 208 are never legal.
     * - A wall move is checked with wallLegal().
     * - A pawn move is legal only if its destination appears in the list given by pawnMoves().
     *
     * @param move The move to test.
     * @return true if the move can be played now, false otherwise.
     *
     * @note The AI uses this as a safety net before answering the referee: an illegal move loses the game.
     */
    bool State::legal(Move move) const
    {
        if (move > 208)
            return false;
        if (!isPawnMove(move))
            return wallLegal(move);
        Move legalPawnDestinations[5];
        int destinationCount = pawnMoves(legalPawnDestinations);
        for (int i = 0; i < destinationCount; ++i)
            if (legalPawnDestinations[i] == move)
                return true;
        return false;
    }

    /**
     * @brief Converts a move to a short human-readable text (for debugging and tools).
     *
     * Notation:
     *  - pawn move: column letter `a`..`i` then rank `1`..`9`, rank 1 being the bottom row. Example: `e2`.
     *  - wall: column letter `a`..`h` of its slot, the LOWER of the two ranks it lies between (`1`..`8`),
     *    then `h` (horizontal) or `v` (vertical). Examples: `e3h`, `a8v`.
     *
     * @param move The move to convert.
     * @return The text form of the move.
     *
     * @note This is NOT the format used with the referee (which uses `P x y`, `H x y`, `V x y`).
     */
    std::string moveToString(Move move)
    {
        std::string text;
        if (isPawnMove(move))
        {
            text += (char)('a' + move % 9);
            text += (char)('1' + (8 - move / 9));
        }
        else
        {
            int wallSlot = slotOf(move);
            int slotRow = wallSlot >> 3;
            int slotColumn = wallSlot & 7;
            text += (char)('a' + slotColumn);
            text += (char)('0' + (8 - slotRow));
            text += isHWall(move) ? 'h' : 'v';
        }
        return text;
    }


    /**
     * @brief Converts a text move (see moveToString() for the notation) back to a Move.
     *
     * @param[in]  text    The text to parse, for example `e2`, `e3h` or `a8v`.
     * @param[out] outMove Receives the move when parsing succeeds; untouched otherwise.
     * @return true if @p text is well formed, false otherwise.
     *
     * @warning Only the SYNTAX is checked (valid letters, ranks in range). Whether the move is allowed
     *          in the current position must still be checked with State::legal().
     */
    bool parseMove(const std::string& text, Move& outMove)
    {
        if (text.size() < 2 || text[0] < 'a' || text[0] > 'i' || text[1] < '1' || text[1] > '9')
            return false;
        int column = text[0] - 'a';
        int rank = text[1] - '0';
        if (text.size() == 2)
        {
            outMove = (Move)((9 - rank) * 9 + column);
            return true;
        }
        // walls only exist on the 8x8 slot grid
        if (text.size() != 3 || column > 7 || rank > 8)
            return false;
        int slotRow = 8 - rank;

        if (text[2] == 'h')
        {
            outMove = hMove(slotRow * 8 + column);
            return true;
        }
        if (text[2] == 'v')
        {
            outMove = vMove(slotRow * 8 + column);
            return true;
        }
        return false;
    }

    /**
     * @brief Draws the board as text (for debugging and the console tools).
     *
     * Legend: `X` = player 0, `O` = player 1, `.` = empty cell,
     * `|` = vertical wall between two cells, `-` = horizontal wall below a cell.
     * Columns are labelled `a`..`i` and ranks `1`..`9` (rank 1 at the bottom).
     * The number of walls left of each player is printed under the board.
     *
     * @param state The state to draw.
     * @return A multi-line string ready to print.
     */
    std::string boardToString(const State& state)
    {
        std::string board = "    a b c d e f g h i\n";
        for (int row = 0; row < 9; ++row)
        {
            board += ' ';
            board += (char)('0' + 9 - row);
            board += "  ";

            for (int column = 0; column < 9; ++column)
            {

                int cell = row * 9 + column;
                board += (state.m_position[0] == cell) ? 'X' : (state.m_position[1] == cell) ? 'O' : '.';
                if (column < 8)
                    board += state.canStep(cell, DirE) ? ' ' : '|';
            }
            board += '\n';
            if (row < 8) {
                board += "    ";
                for (int column = 0; column < 9; ++column)
                {
                    board += state.canStep(row * 9 + column, DirS) ? ' ' : '-';
                    if (column < 8)
                        board += ' ';
                }
                board += '\n';
            }
        }
        board += "X (player 0) walls: " + std::to_string(state.m_wallsL[0]) + "   O (player 1) walls: " + std::to_string(state.m_wallsL[1]) + "\n";
        return board;
    }
}  // namespace quoridor