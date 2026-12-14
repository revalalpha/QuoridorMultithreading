// mcts.h - Multithreaded MCTS(shared tree, "tree parallelism") for Quoridor.
//
// Standard C++ synchronization primitives used explicitly:
//   std::thread             : persistent worker pool (created once, reused for every move)
//   std::condition_variable : cvStart_ wakes the workers; cvDone_ wakes the main thread
//   std::mutex + std::unique_lock / std::scoped_lock 
//							 : start/stop handshake, and node expansion (256 mutexes spread over the nodes, try_lock: never waits -> no deadlock)
//   std::atomic             : node statistics (visits, wins, virtual loss), stop flag
//
// Search optimizations:
//   1. Compact 32-byte state + 1-byte moves, incremental Zobrist hash (quoridor.h)
//   2. Heuristic-guided rollouts (shortest path, cached distance maps)
//   3. Pruning: walls are generated in the tree only near the pawns
//   4. Preallocated node pool, contiguous children (cache-friendly), no allocation during search
//   5. Contention reduction: virtual loss, try_lock, relaxed atomics, 64-byte-aligned per-thread counters

#pragma once
#include "../Rules/quoridor.h"

#include <vector>
#include <cmath>
#include <array>
#include <chrono>
#include <random>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <algorithm>

#include "../Rules/quoridor.h"
#ifndef MCTS_C
#define MCTS_C 1.414            // UCB1 exploration constant
#endif
#ifndef MCTS_ROLLOUT
#define MCTS_ROLLOUT 1         // leaf value: 1 = heuristic rollout (stronger at 1 s per move), 0 = static evaluation
#endif
#ifndef MCTS_K
#define MCTS_K 0.9              // steepness of the leaf evaluation (win probability per tempo)
#endif
#ifndef MCTS_WALL_WEIGHT
#define MCTS_WALL_WEIGHT 0.2    // value, in tempi, of one wall in hand
#endif
#ifndef MCTS_TEMPO
#define MCTS_TEMPO 0.5          // advantage of the side to move, in tempi
#endif
#ifndef MCTS_BIAS
#define MCTS_BIAS 0.3           // weight of the move-ordering score in the selection formula
#endif
#ifndef MCTS_WIDEN
#define MCTS_WIDEN 1.0          // progressive widening: moves allowed = 2 + MCTS_WIDEN * sqrt(visits)
#endif
#ifndef MCTS_PERSONALITY
#define MCTS_PERSONALITY 0.2    // random +-20% variation of C, K and the wall weight, drawn once per engine
#endif

namespace quoridor
{
	template<std::size_t MAX_MOVES = 133>
	class MCTS
	{
		static_assert(MAX_MOVES >= 5 + 128);

	public:
		explicit MCTS(const State& rootState, std::size_t maxNodes = 200000)
			: _maxNodes(maxNodes), _maxLists(maxNodes/4)
		{
			std::random_device rd;
			_rngState = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^ rootState.m_key;
			if (_rngState == 0)
				_rngState = 0x9E3779B97F4A7C15ull;

			_c = Vary(MCTS_C);
			_k = Vary(MCTS_K);
			_wallWeight = Vary(MCTS_WALL_WEIGHT);

			states.reserve(_maxNodes);
			parents.reserve(_maxNodes);
			moves.reserve(_maxNodes);
			visits.reserve(_maxNodes);
			wins.reserve(_maxNodes);
			listOf.reserve(_maxNodes);
			proven.reserve(_maxNodes);
			solveDepth.reserve(_maxNodes);
			bias.reserve(_maxNodes);

			lists.reserve(_maxLists);

			Reset(rootState);
		}

		void Advance(Move m)
		{
			State next = states[0];
			next.apply(m);

			int child = -1;
			if (listOf[0] >= 0)
			{
				const Lists& L = lists[listOf[0]];
				for (int i = 0; i < L.childrenCount; ++i)
					if (moves[L.children[i]] == m)
						child = L.children[i];
			}

			if (child < 0 || states[child].m_key != next.m_key)
				Reset(next);
			else
				Reroot(child);
		}

		void RunIteration()
		{
			int node = 0;

			while (proven[node] == 0)
			{
				if (visits[node] == 0 || !EnsureLists(node))
					break;

				const Lists& L = lists[listOf[node]];
				if (L.untriedCount > 0 && L.childrenCount < Widen(visits[node]))
					break;

				const int next = SelectNode(node);
				if (next < 0)
					break;
				node = next;
			}

			if (proven[node] == 0 && listOf[node] >= 0 && states.size() < _maxNodes)
			{
				Lists& L = lists[listOf[node]];
				if (L.untriedCount > 0)
				{
					const int slot = --L.untriedCount;
					const Move a = L.untried[slot];
					State next = states[node];
					next.apply(a);
					node = AddNode(next, node, a, L.prior[slot]);
				}
			}

			const double reward = proven[node] != 0 ? (proven[node] > 0 ? 1.0 : 0.0)
				: (MCTS_ROLLOUT ? Rollout(states[node]) : Evaluate(states[node]));

			Backpropagation(node, reward);
		}

		Move SearchForTime(int budgetMs, int marginMs = -1, const std::vector<uint64_t>* avoid = nullptr)
		{
			using clock = std::chrono::steady_clock;
			
			const int margin = (marginMs >= 0) ? marginMs : std::max(20, budgetMs / 20);
			const auto deadline = clock::now() + std::chrono::milliseconds(std::max(1, budgetMs - margin));

			EnsureLists(0);
			do
			{
				RunIteration();
			} while (proven[0] == 0 && clock::now() < deadline);

			return BestMove(avoid);
		}

	private:
		struct Lists
		{
			std::array<int, MAX_MOVES> children;
			std::array<Move, MAX_MOVES> untried;
			std::array<int8_t, MAX_MOVES> prior;
			int childrenCount;
			int untriedCount;
		};

		static constexpr int MAX_PLIES = 200;
		static constexpr int GREEDY_PERCENT = 80;
		static constexpr int WALL_PERCENT = 20;
		static constexpr int MIN_WALL_SCORE = 1;

		const std::size_t _maxNodes;
		const std::size_t _maxLists;

		std::vector<State> states;
		std::vector<int> parents;
		std::vector<Move> moves;
		std::vector<int> visits;
		std::vector<double> wins;
		std::vector<int> listOf;
		std::vector<Lists> lists;
		std::vector<int8_t> bias;

		std::vector<int8_t> proven;
		std::vector<int16_t> solveDepth;

		double _c, _k, _wallWeight;
		uint64_t _rngState = 0x9E3779B97F4A7C15ull;

		double Vary(double base)
		{
			return base * (1.0 + MCTS_PERSONALITY * (2.0 * NextRand(1000) / 999.0 - 1.0));
		}

		void Reset(const State& s)
		{
			states.clear();
			parents.clear();
			moves.clear();
			visits.clear();
			wins.clear();
			listOf.clear();
			lists.clear();
			proven.clear();
			bias.clear();
			solveDepth.clear();
			AddNode(s, -1, Move{}, 0);
		}

		int AddNode(State s, int parent, Move a, int8_t prior)
		{
			const int id = static_cast<int>(states.size());
			int8_t status = 0;
			int16_t depth = 0;

			if (s.winner() != -1) status = 1;
			else
				SolveRace(s, status, depth);

			states.push_back(s);
			parents.push_back(parent);
			moves.push_back(a);
			visits.push_back(0);
			wins.push_back(0);
			listOf.push_back(-1);
			proven.push_back(s.winner() != -1 ? 1 : 0);
			bias.push_back(prior);
			solveDepth.push_back(0);

			if (parent != -1)
			{
				Lists& L = lists[listOf[parent]];
				L.children[L.childrenCount++] = id;
			}

			return id;
		}

		static void SolveRace(const State& s, int8_t& status, int16_t& depth)
		{
			if (s.m_wallsLeft[0] != 0 || s.m_wallsLeft[1] != 0)
				return;
			const int me = s.m_turn, opp = me ^ 1;
			const int dMe = s.shortest(s.m_position[me], goalRow(opp));
			const int dOpp = s.shortest(s.m_position[opp], goalRow(opp));
			if (dMe < 0 || dOpp < 0)
				return;
			if (dOpp - dMe >= 3)
			{
				status = -1;
				depth = static_cast<int16_t>(2 * dMe - 1);
			}
			else if (dOpp - dMe <= -4)
			{
				status = 1;
				depth = static_cast<int16_t>(2 * dOpp);
			}
		}

		bool EnsureLists(int node)
		{
			if (listOf[node] >= 0)
				return true;
			if (lists.size() >= _maxLists)
				return false;

			Lists& L = lists.emplace_back();
			L.childrenCount = 0;
			L.untriedCount = GenerateMoves(states[node],  L.untried.data(), L.prior.data());
			listOf[node] = static_cast<int>(lists.size()) - 1;

			return true;
		}

		static int Widen(int nodeVisits)
		{
			return 2 + static_cast<int>(std::sqrt(static_cast<double>(nodeVisits)));
		}

		double Evaluate(const State& s) const
		{
			const int me = s.m_turn, opp = me ^ 1;
			int8_t dMe[81], dOpp[81];
			s.distMap(goalRow(me), dMe);
			s.distMap(goalRow(opp), dOpp);
			const double advantage = (dOpp[s.m_position[opp]] - dMe[s.m_position[me]]) + MCTS_TEMPO
				+ _wallWeight * (s.m_wallsLeft[me] - s.m_wallsLeft[opp]);
			return 1.0 / (1.0 + std::exp(_k * advantage));
		}

		int SelectNode(int node)
		{
			const Lists& L = lists[listOf[node]];
			int bestChild = -1;
			double bestScore = -1e9;
			double log_n = std::log(static_cast<double>(std::max(1, visits[node])));

			for (int i = 0; i < L.childrenCount; i++)
			{
				int child = L.children[i];

				if (proven[child] < 0) continue;

				const double prior = std::clamp((bias[child] + 2) / 8.0, 0.0, 1.0);
				const double score = wins[child] / visits[child]
					+ _c * std::sqrt(log_n / visits[child])
					+ MCTS_BIAS * prior / (visits[child] + 1);

				if (score > bestScore)
				{
					bestScore = score;
					bestChild = child;
				}
			}

			return bestChild;
		}

		void Backpropagation(int node, double reward)
		{
			while (node != -1)
			{
				visits[node]++;
				wins[node] += reward;
				reward = 1.0 - reward;

				if (proven[node] != 0 && parents[node] != -1)
					Solve(parents[node], node);

				node = parents[node];
			}
		}

		void Solve(int parent, int child)
		{
			if (proven[child] > 0)
			{
				const int d = solveDepth[child] + 1;
				if (proven[parent] == 0 || d < solveDepth[parent])
				{
					proven[parent] = -1;
					solveDepth[parent] = static_cast<int16_t>(d);
				}
				return;
			}

			const Lists& L = lists[listOf[parent]];
			if (proven[parent] < 0 || L.untriedCount > 0)
				return;
			
			int longest = 0;
			for (int i = 0; i < L.childrenCount; ++i)
			{
				if (proven[L.children[i]] >= 0)
					return;
				longest = std::max<int>(longest, solveDepth[L.children[i]]);
			}
			proven[parent] = 1;
			solveDepth[parent] = static_cast<int16_t>(longest + 1);
		}

		bool Repeats(int child, const std::vector<uint64_t>& known) const
		{
			auto seen = [&known](uint64_t key)
				{
					return std::find(known.begin(), known.end(), key) != known.end();
				};

			if (seen(states[child].m_key))
				return true;
			if (listOf[child] < 0)
				return false;

			const Lists& L = lists[listOf[child]];
			int reply = -1;

			for (int i = 0; i < L.childrenCount; ++i)
				if (reply < 0 || visits[L.children[i]] > visits[reply])
					reply = L.children[i];
			
			return reply >= 0 && seen(states[reply].m_key);
		}

		Move BestMove(const std::vector<uint64_t>* avoid) const
		{
			if (listOf[0] < 0)
				return Move{};
			const Lists& L = lists[listOf[0]];

			int bestChild = -1;
			int bestKey = INT_MIN;

			for(int pass = 0; pass < 2 && bestChild < 0; ++pass)

			for (int i = 0; i < L.childrenCount; ++i)
			{
				const int child = L.children[i];
				if(pass == 0 && avoid && proven[child] <= 0 && Repeats(child, *avoid))
					continue;

				int key = proven[child] > 0 ? INT_MAX - solveDepth[child]
					: proven[child] < 0 ? solveDepth[child] - (1 << 30)
					: visits[child];
				if (key > bestKey)
				{
					bestKey = key;
					bestChild = child;
				}
			}

			if (bestChild == -1)
				return (L.untriedCount > 0) ? L.untried[L.untriedCount - 1] : Move{};

			return moves[bestChild];
		}

		void Reroot(int newRoot)
		{
			const int n = static_cast<int>(states.size());
			std::vector<int> remap(n, -1);
			int kept = 0;

			for (int i = newRoot; i < n; ++i)
			{
				if (i == newRoot || remap[parents[i]] >= 0)
					remap[i] = kept++;
			}
			
			std::vector<Lists> keptLists;
			for (int i = newRoot; i < n; ++i)
			{
				const int j = remap[i];
				if (j < 0)
					continue;

				const int parent = (i == newRoot) ? -1 : remap[parents[i]];
				const int list = listOf[i];
				states[j] = states[i];
				parents[j] = parent;
				moves[j] = moves[i];
				visits[j] = visits[i];
				wins[j] = wins[i];
				bias[j] = bias[i];
				proven[j] = proven[i];
				solveDepth[j] = solveDepth[i];

				if (list < 0)
				{
					listOf[j] = -1;
					continue;
				}
				Lists L = lists[list];
				for (int k = 0; k < L.childrenCount; ++k)
					L.children[k] = remap[L.children[k]];
				
				listOf[j] = static_cast<int>(keptLists.size());
				keptLists.push_back(L);
			}

			states.resize(kept);
			parents.resize(kept);
			moves.resize(kept);
			visits.resize(kept);
			wins.resize(kept);
			listOf.resize(kept);
			proven.resize(kept);
			bias.resize(kept);
			solveDepth.resize(kept);
			lists.assign(keptLists.begin(), keptLists.end());
		}

		static void EdgeSlots(uint64_t& h, uint64_t& v, int r, int c, int dir)
		{
			auto add = [](uint64_t& mask, int row, int col)
				{
					if (row >= 0 && row < 8 && col >= 0 && col < 8)
						mask |= 1ull << (row * 8 + col);
				};

			switch (dir)
			{
			case DirN: add(h, r - 1, c); add(h, r - 1, c - 1);  break;
			case DirS: add(h, r, c);	 add(h, r, c - 1);		break;
			case DirW: add(v, r, c - 1); add(v, r - 1, c - 1);  break;
			default:   add(v, r, c);	 add(v, r - 1, c);		break;
			}
		}

		static int MasksToMoves(uint64_t h, uint64_t v, Move* out)
		{
			int n = 0;
			for (; h; h &= h - 1) //Décalage de bit
				out[n++] = hMove(ctz64(h));
			for (; v; v &= v - 1) //Décalage de bit
				out[n++] = vMove(ctz64(v));
			return n;
		}

		static int WallScore(const State& s, Move wall, int distMe, int distOpp)
		{
			if (!s.wallFree(wall))
				return INT_MIN;
			
			State t = s;
			(isHWall(wall) ? t.m_horizontalWalls : t.m_verticalWalls) |= 1ull << slotOf(wall);
			const int me = s.m_turn, opp = me ^ 1;
			const int a = t.shortest(s.m_position[me], goalRow(me));
			const int b = t.shortest(s.m_position[opp], goalRow(opp));
			return (a < 0 || b < 0) ? INT_MIN : (b - distOpp) - (a - distMe);
		}

		int GenerateMoves(const quoridor::State& s, Move* out, int8_t* prior)
		{
			struct Candidate { int score; Move move; };
			Candidate cand[MAX_MOVES];
			int n = 0;

			const int me = s.m_turn, opp = me ^ 1;
			int8_t distMe[81], distOpp[81];

			s.distMap(goalRow(me), distMe);
			s.distMap(goalRow(opp), distOpp);

			const int dMe = distMe[s.m_position[me]];
			const int dOpp = distOpp[s.m_position[opp]];

			Move pawn[5];
			const int pawnCount = s.pawnMoves(pawn);

			for (int i = 0; i < pawnCount; ++i)
			{
				cand[n++] = { pawn[i] / 9 == goalRow(me) ? 100 : dMe - distMe[pawn[i]], pawn[i] };
			}

			if (s.m_wallsLeft[me] > 0)
			{
				uint64_t h = 0, v = 0;
				int cell = s.m_position[opp];

				for (bool moved = true; moved && distOpp[cell] > 0;)
				{
					moved = false;
					for (int d = 0; d < 4 && !moved; ++d)
					{
						if (!s.canStep(cell, d) || distOpp[cell + DELTA[d]] != distOpp[cell] - 1)
							continue;
						EdgeSlots(h, v, cell / 9, cell % 9, d);
						cell += DELTA[d];
						moved = true;
					}
				}

				Move walls[128];
				const int wallCount = MasksToMoves(h, v, walls);
				
				for (int i = 0; i < wallCount; ++i)
				{
					const int score = WallScore(s, walls[i], dMe, dOpp);
					if (score >= MIN_WALL_SCORE)
						cand[n++] = { score, walls[i] };
				}
			}

			std::sort(cand, cand + n, [](const Candidate& a, const Candidate& b)
				{
					return a.score < b.score;
				});

			for (int i = 0; i < n; ++i)
			{
				out[i] = cand[i].move;
				prior[i] = static_cast<int8_t>(std::clamp(cand[i].score, -100, 100));
			}

			return n;
		}

		bool RolloutWall(State& sim, int8_t(*dist)[81]) const
		{
			const int me = sim.m_turn, opp = me ^ 1;
			const int cell = sim.m_position[opp];
			const int dOpp = dist[opp][cell];
			const int dMe = dist[me][sim.m_position[me]];

			for (int d = 0; d < 4; ++d)
			{
				if (!sim.canStep(cell, d) || dist[opp][cell + DELTA[d]] != dOpp - 1)
					continue;

				uint64_t h = 0, v = 0;
				EdgeSlots(h, v, cell / 9, cell % 9, d);

				Move walls[4];
				const int count = MasksToMoves(h, v, walls);

				for (int i = 0; i < count; ++i)
				{
					if (WallScore(sim, walls[i], dMe, dOpp) < MIN_WALL_SCORE)
						continue;

					sim.apply(walls[i]);
					sim.distMap(goalRow(0), dist[0]);
					sim.distMap(goalRow(1), dist[1]);
					return true;
				}
				return false;
			}
			return false;
		}

		double Rollout(const State& nodeState)
		{
			const int justMovedPlayer = nodeState.m_turn ^ 1;

			State sim = nodeState;
			Move pawn[5];
			int8_t dist[2][81];
			sim.distMap(goalRow(0), dist[0]);
			sim.distMap(goalRow(1), dist[1]);

			for (int ply = 0; ply < MAX_PLIES && sim.winner() == -1; ++ply)
			{
				const int me = sim.m_turn;

				if (sim.m_wallsLeft[me] > 0 && NextRand(100) < WALL_PERCENT && RolloutWall(sim, dist))
					continue;

				const int count = sim.pawnMoves(pawn);
				Move chosen = pawn[0];
				if (NextRand(100) < GREEDY_PERCENT)
				{
					int bestDist = 100, ties = 0;
					for (int i = 0; i < count; ++i)
					{
						const int d = dist[me][pawn[i]];
						if (d < bestDist)
						{
							bestDist = d;
							ties = 1;
							chosen = pawn[i];
						}
						else if (d == bestDist && NextRand(++ties) == 0)
							chosen = pawn[i];
					}
				}
				else
				{
					chosen = pawn[NextRand(static_cast<uint32_t>(count))];
				}
				sim.apply(chosen);
			}

			int w = sim.winner();
			if (w == -1)
			{
				const int me = sim.m_turn;
				w = (dist[me][sim.m_position[me]] <= dist[me ^ 1][sim.m_position[me ^ 1]]) ? me : (me ^ 1);
			}

			return (w == justMovedPlayer) ? 1.0 : 0.0;
		}


		uint32_t NextRand(uint32_t maxExclusive)
		{
			_rngState ^= _rngState << 13;
			_rngState ^= _rngState >> 7;
			_rngState ^= _rngState << 17;
			return static_cast<uint32_t>(((_rngState >> 32) * static_cast<uint64_t>(maxExclusive)) >> 32);
		}
	};
};