////Application.cpp
////Run tests for the Quoridor rules engine made by AI
//
///**
// * @file Application.h
// * @brief Unit tests and a small demo for the Quoridor rules engine (Rules/quoridor.h, Rules/quoridor.cpp).
// *
// * Call application::runAllTests() from main(). Each test is a small function using CHECK(condition);
// * a failed check prints the line number and the condition, and the final return code is non-zero.
// */
//#include <cstdio>
//#include <cstdint>
//#include <string>
//
//#include <iostream>
//#include "../Rules/quoridor.h"
//#include "../MCTS/mcts.h" 
//
//using namespace quoridor;
//
//namespace application
//{
//
//    static int g_failures = 0;
//    static int g_checks = 0;
//
//#define CHECK(condition)                                                              \
//    do {                                                                              \
//        ++g_checks;                                                                   \
//        if (!(condition)) {                                                           \
//            std::printf("FAIL  line %d : %s\n", __LINE__, #condition);                \
//            ++g_failures;                                                             \
//        }                                                                             \
//    } while (0)
//
//    // Small deterministic random generator (xorshift64).
//    struct TestRng
//    {
//        uint64_t state;
//        explicit TestRng(uint64_t seed) : state(seed) {}
//        uint32_t below(uint32_t n)
//        {
//            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
//            return (uint32_t)(((state >> 32) * (uint64_t)n) >> 32);
//        }
//    };
//
//    static bool containsMove(const Move* moves, int count, int cell)
//    {
//        for (int i = 0; i < count; ++i)
//            if (moves[i] == cell)
//                return true;
//        return false;
//    }
//
//    // ---------------------------------------------------------------- tests
//    static void testInitialState()
//    {
//        State state = State::initial();
//        Move moves[5];
//
//        CHECK(state.m_turn == 0);
//        CHECK(state.m_position[0] == 76 && state.m_position[1] == 4);
//        CHECK(state.m_wallsLeft[0] == 10 && state.m_wallsLeft[1] == 10);
//        CHECK(state.winner() == -1);
//        CHECK(state.m_key == state.computeKey());
//
//        int count = state.pawnMoves(moves);
//        CHECK(count == 3);                                   // north, west, east (no south: board edge)
//        CHECK(containsMove(moves, count, 67));               // e2
//        CHECK(containsMove(moves, count, 75));               // d1
//        CHECK(containsMove(moves, count, 77));               // f1
//
//        CHECK(state.shortest(76, goalRow(0)) == 8);
//        CHECK(state.shortest(4, goalRow(1)) == 8);
//
//        int8_t distances[81];
//        state.distMap(goalRow(0), distances);
//        CHECK(distances[76] == 8);
//        CHECK(distances[4] == 0);                            // already on the goal row
//    }
//
//    static void testBoardEdges()
//    {
//        State state = State::initial();
//        CHECK(!state.canStep(0, DirN) && !state.canStep(0, DirW));   // top-left corner
//        CHECK(state.canStep(0, DirS) && state.canStep(0, DirE));
//        CHECK(!state.canStep(80, DirS) && !state.canStep(80, DirE)); // bottom-right corner
//        CHECK(state.canStep(80, DirN) && state.canStep(80, DirW));
//    }
//
//    static void testWallBlocksMovement()
//    {
//        State state = State::initial();
//        // Horizontal wall slot (3,3): between rows 3 and 4, covers columns 3 and 4.
//        state.m_horizontalWalls |= 1ull << (3 * 8 + 3);
//        CHECK(!state.canStep(4 * 9 + 3, DirN));   // (4,3) cannot go up
//        CHECK(!state.canStep(4 * 9 + 4, DirN));   // (4,4) cannot go up
//        CHECK(!state.canStep(3 * 9 + 3, DirS));   // (3,3) cannot go down
//        CHECK(!state.canStep(3 * 9 + 4, DirS));   // (3,4) cannot go down
//        CHECK(state.canStep(4 * 9 + 2, DirN));    // neighbours are free
//        CHECK(state.canStep(4 * 9 + 5, DirN));
//
//        // Vertical wall slot (3,3): between columns 3 and 4, covers rows 3 and 4.
//        State other = State::initial();
//        other.m_verticalWalls |= 1ull << (3 * 8 + 3);
//        CHECK(!other.canStep(3 * 9 + 3, DirE));
//        CHECK(!other.canStep(4 * 9 + 3, DirE));
//        CHECK(!other.canStep(3 * 9 + 4, DirW));
//        CHECK(!other.canStep(4 * 9 + 4, DirW));
//        CHECK(other.canStep(5 * 9 + 3, DirE));
//    }
//
//    static void testJumps()
//    {
//        State state = State::initial();
//        state.m_position[0] = 4 * 9 + 4;   // player 0 on (row 4, col 4)
//        state.m_position[1] = 3 * 9 + 4;   // player 1 just above
//        state.m_key = state.computeKey();
//
//        Move moves[5];
//        int count = state.pawnMoves(moves);
//        CHECK(containsMove(moves, count, 2 * 9 + 4));    // straight jump
//        CHECK(!containsMove(moves, count, 3 * 9 + 4));   // cannot land on the opponent
//
//        // Wall behind the opponent: straight jump impossible, two diagonal jumps appear.
//        state.m_horizontalWalls |= 1ull << (2 * 8 + 4);
//        count = state.pawnMoves(moves);
//        CHECK(!containsMove(moves, count, 2 * 9 + 4));
//        CHECK(containsMove(moves, count, 3 * 9 + 3));
//        CHECK(containsMove(moves, count, 3 * 9 + 5));
//    }
//
//    static void testWallPlacementRules()
//    {
//        State state = State::initial();
//        Move horizontal = hMove(3 * 8 + 3);
//        CHECK(state.wallLegal(horizontal));
//        state.apply(horizontal);
//        state.m_turn = 0;                                       // give the turn back to player 0
//
//        CHECK(!state.wallLegal(horizontal));                    // same slot
//        CHECK(!state.wallLegal(hMove(3 * 8 + 4)));              // overlap on the right
//        CHECK(!state.wallLegal(hMove(3 * 8 + 2)));              // overlap on the left
//        CHECK(!state.wallLegal(vMove(3 * 8 + 3)));              // crossing
//        CHECK(state.wallLegal(vMove(3 * 8 + 2)));               // different slot: fine
//        CHECK(state.wallLegal(hMove(3 * 8 + 5)));               // touching end to end: fine
//        CHECK(state.wallLegal(hMove(4 * 8 + 3)));               // another row: fine
//
//        CHECK(!state.wallLegal(5));                             // a pawn move is not a wall
//        CHECK(!state.legal(209));                               // out of range
//        CHECK(!state.legal(255));
//    }
//
//    static void testWallCannotTrapPlayer()
//    {
//        State state = State::initial();
//        state.m_position[0] = 72;                              // player 0 in the bottom-left corner (a1)
//        state.m_horizontalWalls |= 1ull << (7 * 8 + 0);        // blocks going up from a1 and b1
//        state.m_key = state.computeKey();
//
//        CHECK(!state.wallLegal(vMove(7 * 8 + 1)));             // would close the pocket {a1, b1}
//        CHECK(state.wallLegal(vMove(6 * 8 + 1)));              // does not close it
//    }
//
//    static void testNoWallsLeft()
//    {
//        State state = State::initial();
//        state.m_wallsLeft[0] = 0;
//        CHECK(!state.wallLegal(hMove(0)));
//        CHECK(!state.legal(hMove(0)));
//    }
//
//    static void testApplyAndTurns()
//    {
//        State state = State::initial();
//        state.apply(67);                                        // player 0 -> e2
//        CHECK(state.m_position[0] == 67);
//        CHECK(state.m_turn == 1);
//        CHECK(state.m_key == state.computeKey());
//
//        state.apply(hMove(0));                                  // player 1 places a wall
//        CHECK(state.m_wallsLeft[1] == 9 && state.m_wallsLeft[0] == 10);
//        CHECK(state.m_turn == 0);
//        CHECK((state.m_horizontalWalls & 1ull) == 1ull);
//        CHECK(state.m_key == state.computeKey());
//    }
//
//    static void testWinner()
//    {
//        State state = State::initial();
//        state.m_position[0] = 4;
//        CHECK(state.winner() == 0);
//        state = State::initial();
//        state.m_position[1] = 76;
//        CHECK(state.winner() == 1);
//    }
//
//    static void testNotation()
//    {
//        Move move;
//        //CHECK(parseMove("e2", move) && move == 7 * 9 + 4 && moveToString(move) == "e2");
//        //CHECK(parseMove("e3h", move) && isHWall(move) && moveToString(move) == "e3h");
//        //CHECK(parseMove("a8v", move) && isVWall(move) && moveToString(move) == "a8v");
//        //CHECK(!parseMove("z9", move));
//        //CHECK(!parseMove("e9h", move));                         // wall rank only goes up to 8
//    }
//
//    // Random games: hash stays consistent, every played move is legal, nobody is ever trapped.
//    static void testRandomGames()
//    {
//        TestRng rng(42);
//        int finishedGames = 0;
//        for (int game = 0; game < 300; ++game)
//        {
//            State state = State::initial();
//            for (int ply = 0; ply < 400 && state.winner() < 0; ++ply)
//            {
//                Move chosen;
//                if (state.m_wallsLeft[state.m_turn] > 0 && rng.below(3) == 0)
//                {
//                    Move wall = rng.below(2) ? hMove((int)rng.below(64)) : vMove((int)rng.below(64));
//                    if (!state.wallLegal(wall))
//                        continue;
//                    chosen = wall;
//                }
//                else
//                {
//                    Move moves[5];
//                    int count = state.pawnMoves(moves);
//                    CHECK(count >= 1);
//                    chosen = moves[rng.below((uint32_t)count)];
//                }
//                CHECK(state.legal(chosen));
//                state.apply(chosen);
//                CHECK(state.m_key == state.computeKey());
//                CHECK(state.shortest(state.m_position[0], goalRow(0)) >= 0);
//                CHECK(state.shortest(state.m_position[1], goalRow(1)) >= 0);
//            }
//            if (state.winner() >= 0)
//                ++finishedGames;
//        }
//        std::printf("  random games finished: %d / 300\n", finishedGames);
//        CHECK(finishedGames > 100);
//    }
//
//    static void testMCTS()
//    {
//        State state = State::initial();
//
//        MCTS<> search(state);
//        Move move = search.SearchForTime(100);
//
//        Move wall;
//        //if (parseMove("d4h", wall) && state.legal(wall))
//        //{
//        //    state.apply(wall);   // player 0 places the horizontal wall d4h
//        //    std::cout << "=== After wall d4h (player 0) ===\n" << boardToString(state) << "\n";
//        //}
//
//        state.apply(move);
//        std::printf("MCTS selected move: %d\n", move);
//        CHECK(state.m_key == state.computeKey());
//    }
//
//    int runAllTests()
//    {
//        g_failures = 0;
//        g_checks = 0;
//
//        std::printf("sizeof(State) = %zu bytes\n", sizeof(State));
//        testInitialState();
//        testBoardEdges();
//        testWallBlocksMovement();
//        testJumps();
//        testWallPlacementRules();
//        testWallCannotTrapPlayer();
//        testNoWallsLeft();
//        testApplyAndTurns();
//        testWinner();
//        testRandomGames();
//		testMCTS();
//
//        if (g_failures == 0)
//            std::printf("ALL TESTS PASSED (%d checks)\n", g_checks);
//        else
//            std::printf("%d FAILURE(S) out of %d checks\n", g_failures, g_checks);
//        return g_failures == 0 ? 0 : 1;
//    }
//
//}  // namespace application