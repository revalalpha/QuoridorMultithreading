#include <chrono>
#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

#include "Rules/quoridor.h"
#include "MCTS/mcts.h"

// Our board has player 0 starting on row 8 (cell y = 8) and walking towards y = 0. If the referee numbers rows
// from the other side (its player 0 starts on y = 0), every coordinate must be mirrored on the way in and out.
constexpr bool FLIP_Y = true;

// Mirrors a move vertically (pawn row y -> 8 - y, wall slot row y -> 7 - y). Applying it twice gives the move back.
static quoridor::Move FlipY(quoridor::Move m)
{
	using namespace quoridor;
	if (!FLIP_Y)
		return m;
	if (isPawnMove(m))
		return static_cast<Move>((8 - m / 9) * 9 + m % 9);
	const int slot = slotOf(m);
	const int flipped = (7 - slot / 8) * 8 + slot % 8;
	return isHWall(m) ? hMove(flipped) : vMove(flipped);
}

int main()
{
	using namespace quoridor;
	using Searcher = MCTS<>;

	int coresCount = 1;   // read for the referee protocol: the search is single-threaded
	int budgetMS = 100;
	State state = State::initial();
	std::vector<uint64_t> seen;       // every position of the game so far, so the search can avoid loops
	std::unique_ptr<Searcher> mcts;   // kept between moves (tree reuse); always rooted on `state`

	std::cerr << "[BOOT] IA demarree" << std::endl;

	// Searches, plays and prints our move. An illegal move loses the game, so it is checked first.
	// `turnStart` is when the referee's message arrived: the time already spent (tree update) is taken off the budget.
	auto play = [&](std::chrono::steady_clock::time_point turnStart)
		{
			if (!mcts)
				mcts = std::make_unique<Searcher>(state);

			const int spentMs = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - turnStart).count());
			Move aiMove = mcts->SearchForTime(std::max(1, budgetMS - spentMs), -1, &seen);
			if (!state.legal(aiMove))
			{
				Move pawn[5];
				state.pawnMoves(pawn);
				std::cerr << "[WARN] coup illegal du MCTS (" << moveToString(aiMove) << "), repli sur un deplacement" << std::endl;
				aiMove = pawn[0];
			}

			state.apply(aiMove);
			seen.push_back(state.m_key);

			const std::string out = moveToString(FlipY(aiMove));   // referee coordinates
			std::cerr << "[OUT] " << out << std::endl;
			std::cout << out << std::endl;

			mcts->Advance(aiMove);   // after the answer: the tree update is not on the referee's clock
		};

	std::string line;
	while (std::getline(std::cin, line))
	{
		if (line.empty()) continue;

		const auto turnStart = std::chrono::steady_clock::now();
		std::cerr << "[IN] " << line << std::endl;

		std::istringstream stream(line);
		std::string command;
		stream >> command;

		if (command == "init")
		{
			stream >> coresCount >> budgetMS;
			state = State::initial();
			mcts.reset();
			seen.assign(1, state.m_key);
			std::cerr << "[INIT] cores=" << coresCount << " budgetMS=" << budgetMS << std::endl;
		}
		else if (command == "start")
		{
			state = State::initial();
			mcts.reset();
			seen.assign(1, state.m_key);

			int playerIndex = 0;
			stream >> playerIndex;

			if (playerIndex != 0)
			{
				std::cerr << "[START] Joueur 1 : en attente du premier coup adverse" << std::endl;
				continue;
			}

			std::cerr << "[START] Joueur 0 : lancement MCTS (" << budgetMS << " ms)..." << std::endl;
			play(turnStart);
		}
		else if (command == "position")
		{
			// benchmark hook: silently replays moves (referee coordinates), e.g. "position P 4 1 P 4 7"
			state = State::initial();
			mcts.reset();
			seen.assign(1, state.m_key);
			for (Move m; parseMove(stream, m);)
			{
				m = FlipY(m);
				if (!state.legal(m))
				{
					std::cerr << "[POSITION] coup illegal ignore : " << line << "\n";
					break;
				}
				state.apply(m);
				seen.push_back(state.m_key);
			}
		}
		else if (command == "go")
		{
			// benchmark hook: play the side to move, without waiting for an opponent move
			if (state.winner() == -1)
				play(turnStart);
		}
		else if (command == "move")
		{
			Move opponentMove;
			if (!parseMove(stream, opponentMove) || !state.legal(opponentMove = FlipY(opponentMove)))
			{
				std::cerr << "Coup adverse invalide : " << line << "\n";
				continue;
			}
			state.apply(opponentMove);
			seen.push_back(state.m_key);
			if (mcts)
				mcts->Advance(opponentMove);

			if (state.winner() == -1)
				play(turnStart);
		}
	}

	return 0;
}