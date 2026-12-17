#include <chrono>
#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>
#include <cstdint>
#include <vector>

#include "Rules/quoridor.h"
#include "MCTS/mcts.h"

constexpr bool FLIP_Y = true;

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

	int coresCount = 1;
	int budgetMS = 100;
	State state = State::initial();
	std::vector<uint64_t> seen;
	//shared tree + worker pool, kept between moves
	std::unique_ptr<Searcher> mcts;

	std::cerr << "[BOOT] IA demarree" << std::endl;

	auto play = [&](std::chrono::steady_clock::time_point turnStart)
		{
			//The pool of threads is created ONCE here (after "init" gave the number of cores).
			if (!mcts)
				mcts = std::make_unique<Searcher>(state, coresCount);

			const int spentMs = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - turnStart).count());
			const int remainingMs = std::max(1, budgetMS - spentMs);

			const uint64_t before = mcts->Iterations();
			const auto searchStart = std::chrono::steady_clock::now();
			Move aiMove = mcts->SearchForTime(remainingMs, 5, &seen);
			const double searchSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - searchStart).count();
			const uint64_t iterations = mcts->Iterations() - before;

			std::cerr << "[SEARCH] threads=" << mcts->Workers() << " iterations=" << iterations
				<< " iterations/s=" << static_cast<uint64_t>(iterations / std::max(0.001, searchSeconds))
				<< " nodes=" << mcts->NodeCount() << std::endl;
			if (!state.legal(aiMove))
			{
				Move pawn[5];
				state.pawnMoves(pawn);
				std::cerr << "[WARN] coup illegal du MCTS (" << moveToString(aiMove) << "), repli sur un deplacement" << std::endl;
				aiMove = pawn[0];
			}

			state.apply(aiMove);
			seen.push_back(state.m_key);

			const std::string out = moveToString(FlipY(aiMove));
			std::cerr << "[OUT] " << out << std::endl;
			std::cout << out << std::endl;

			mcts->Advance(aiMove);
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
			mcts.reset();   //joins the old pool; the new one is built with the right thread count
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