// mcts.h - Monte-Carlo Tree Search for Quoridor (single thread).
//
// Search features:
//   1. Distance maps computed once per leaf, shared by the evaluation and the rollout
//   2. Short heuristic rollouts (MCTS_ROLLOUT_PLIES), finished by the static evaluation
//   3. PUCT selection: the move-ordering score becomes a prior probability (softmax)
//   4. RAVE / AMAF: statistics of a move shared with every place it was played later in the iteration
//   5. Transposition table: positions reached by different move orders share one node (the tree is a graph)
//   7. Time management: early stop when the most visited move can no longer be caught up
//   8. Wall generation: offensive walls on every shortest path of the opponent (including gain 0, "preparatory"),
//      and defensive walls next to our own path (they take the slots the opponent would need to block us)
//
// Memory: a node pool and an edge pool (the moves of a node are contiguous edges), no allocation during search.

#pragma once
#include <vector>
#include <cmath>
#include <array>
#include <chrono>
#include <random>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>

#include "../Rules/quoridor.h"

#ifndef MCTS_K
#define MCTS_K 0.9              // steepness of the leaf evaluation (win probability per tempo)
#endif
#ifndef MCTS_WALL_WEIGHT
#define MCTS_WALL_WEIGHT 0.5    // value, in tempi, of one wall in hand
#endif
#ifndef MCTS_TEMPO
#define MCTS_TEMPO 0.5          // advantage of the side to move, in tempi
#endif
#ifndef MCTS_WIDEN
#define MCTS_WIDEN 1.0          // progressive widening: moves allowed = 2 + MCTS_WIDEN * sqrt(visits)
#endif
#ifndef MCTS_PERSONALITY
#define MCTS_PERSONALITY 0.2    // random +-20% variation of the exploration constant, K and the wall weight
#endif
#ifndef MCTS_PUCT
#define MCTS_PUCT 1.0           // PUCT exploration constant
#endif
#ifndef MCTS_PRIOR_T
#define MCTS_PRIOR_T 1.0        // softmax temperature turning move-ordering scores into prior probabilities
#endif
#ifndef MCTS_ROLLOUT_PLIES
#define MCTS_ROLLOUT_PLIES 16   // rollout length before the static evaluation takes over (0 = play to the end)
#endif
#ifndef MCTS_MIX
#define MCTS_MIX 0.5            // leaf value = MIX * rollout + (1 - MIX) * static evaluation of the leaf
#endif
#ifndef MCTS_USE_RAVE
#define MCTS_USE_RAVE 1
#endif
#ifndef MCTS_RAVE_K
#define MCTS_RAVE_K 300.0       // visits at which the RAVE value and the real value weigh the same (beta = 1/2)
#endif
#ifndef MCTS_USE_TT
#define MCTS_USE_TT 1
#endif
#ifndef MCTS_EARLY_STOP
#define MCTS_EARLY_STOP 1
#endif
#ifndef MCTS_DEFENSIVE
#define MCTS_DEFENSIVE 1        // generate defensive and gain-0 walls in the tree
#endif
#ifndef MCTS_DEF_STEPS
#define MCTS_DEF_STEPS 3        // defensive walls: cells of our shortest paths up to this many steps ahead
#endif

namespace quoridor
{
	template<std::size_t MAX_MOVES = 133>
	class MCTS
	{
		static_assert(MAX_MOVES >= 5 + 128);

	public:
		explicit MCTS(const State& rootState, std::size_t maxNodes = 200000)
			: _maxNodes(maxNodes), _maxEdges(maxNodes * 10)
		{
			std::random_device rd;
			_rngState = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^ rootState.m_key;
			if (_rngState == 0)
				_rngState = 0x9E3779B97F4A7C15ull;

			_c = Vary(MCTS_PUCT);
			_k = Vary(MCTS_K);
			_wallWeight = Vary(MCTS_WALL_WEIGHT);

			nodes.reserve(_maxNodes);
			edges.reserve(_maxEdges);

			std::size_t size = 1;
			while (size < 2 * _maxNodes)
				size <<= 1;
			ttKeys.resize(size);
			ttIds.resize(size);

			Reset(rootState);
		}

		/** Moves the root to the position after @p m, keeping the subtree that was already searched. */
		void Advance(Move m)
		{
			State next = nodes[0].s;
			next.apply(m);

			const Node& root = nodes[0];
			for (int i = 0; i < root.expanded; ++i)
			{
				const Edge& e = edges[root.first + i];
				if (e.move == m && e.child >= 0 && nodes[e.child].s.m_key == next.m_key)
				{
					Reroot(e.child);
					return;
				}
			}
			Reset(next);
		}

		/** One selection - expansion - evaluation - backpropagation cycle. */
		void RunIteration()
		{
			path.clear();
			pathEdge.clear();
			int node = 0;
			path.push_back(0);

			while (nodes[node].proven == 0)
			{
				if (nodes[node].visits == 0 || !EnsureEdges(node))
					break;

				const Node& n = nodes[node];
				const bool canExpand = n.expanded < n.count && nodes.size() < _maxNodes;
				bool expandedNow = false;
				int e = -1;

				if (canExpand && n.expanded < Widen(n.visits))
				{
					e = ExpandEdge(node);
					expandedNow = true;
				}
				else
				{
					e = SelectEdge(node);
					if (e < 0 && canExpand)
					{
						e = ExpandEdge(node);
						expandedNow = true;
					}
				}
				if (e < 0)
					break;

				const int child = edges[e].child;
				if (std::find(path.begin(), path.end(), child) != path.end())
					break;   // the graph has a cycle here: evaluate the current node instead

				path.push_back(child);
				pathEdge.push_back(e);
				node = child;
				if (expandedNow)
					break;
			}

			for (auto& p : played)
				p.fill(0);

			double reward;
			const Node& leaf = nodes[node];
			if (leaf.proven != 0)
				reward = leaf.proven > 0 ? 1.0 : 0.0;
			else
			{
				int8_t dist[2][81];
				leaf.s.distMap(goalRow(0), dist[0]);
				leaf.s.distMap(goalRow(1), dist[1]);
				const double evaluate = EvaluateFrom(leaf.s, dist);
				const double rollout = Rollout(leaf.s, dist);
				reward = MCTS_MIX * rollout + (1.0 - MCTS_MIX) * evaluate;
			}

			Backpropagation(reward);
		}

		Move SearchForTime(int budgetMs, int marginMs = -1, const std::vector<uint64_t>* avoid = nullptr)
		{
			using clock = std::chrono::steady_clock;

			const auto start = clock::now();
			const int margin = (marginMs >= 0) ? marginMs : std::max(20, budgetMs / 20);
			const auto deadline = start + std::chrono::milliseconds(std::max(1, budgetMs - margin));

			EnsureEdges(0);
			if (nodes[0].count == 1)   // a single legal move in the list: nothing to think about
				return edges[nodes[0].first].move;

			long iterations = 0;
			do
			{
				RunIteration();
				++iterations;

				if (MCTS_EARLY_STOP && (iterations & 127) == 0 && CannotChange(start, deadline, iterations, avoid))
					break;
			} while (nodes[0].proven == 0 && clock::now() < deadline);

			_lastIterations = iterations;
			return BestMove(avoid);
		}

		long LastIterations() const { return _lastIterations; }

	private:
		struct Node
		{
			State s;
			float wins;
			int visits;
			int first;        // first edge in the edge pool, -1 while the moves are not generated
			int16_t count;    // number of generated moves
			int16_t expanded; // edges [first, first + expanded) have a child node
			int16_t solveDepth;
			int8_t proven;    // > 0: won for the player who moved into this node, < 0: lost for him
		};

		struct Edge
		{
			int child;        // node reached, -1 while not expanded
			float p;          // prior probability (softmax of the move-ordering score)
			float amafWins;   // RAVE statistics, from the point of view of the player who plays this move
			int amafVisits;
			Move move;
		};

		using MoveSet = std::array<uint64_t, 4>;   // one bit per move value (0..208)

		static constexpr int MAX_PLIES = 200;
		static constexpr int GREEDY_PERCENT = 80;
		static constexpr int WALL_PERCENT = 20;
		static constexpr int MIN_WALL_SCORE = 1;

		const std::size_t _maxNodes;
		const std::size_t _maxEdges;

		std::vector<Node> nodes;
		std::vector<Edge> edges;
		std::vector<uint64_t> ttKeys;
		std::vector<int> ttIds;

		std::vector<int> path;       // nodes visited by the current iteration, root first
		std::vector<int> pathEdge;   // pathEdge[i] leads from path[i] to path[i + 1]
		MoveSet played[2];           // moves played by each player after the node being backed up (RAVE)

		double _c, _k, _wallWeight;
		uint64_t _rngState = 0x9E3779B97F4A7C15ull;
		long _lastIterations = 0;

		// ---------------------------------------------------------------- tree management

		double Vary(double base)
		{
			return base * (1.0 + MCTS_PERSONALITY * (2.0 * NextRand(1000) / 999.0 - 1.0));
		}

		void Reset(const State& s)
		{
			nodes.clear();
			edges.clear();
			std::fill(ttIds.begin(), ttIds.end(), -1);
			AddNode(s);
		}

		int TTFind(uint64_t key) const
		{
			const std::size_t mask = ttKeys.size() - 1;
			for (std::size_t i = key & mask;; i = (i + 1) & mask)
			{
				if (ttIds[i] < 0)
					return -1;
				if (ttKeys[i] == key)
					return ttIds[i];
			}
		}

		void TTInsert(uint64_t key, int id)
		{
			const std::size_t mask = ttKeys.size() - 1;
			std::size_t i = key & mask;
			while (ttIds[i] >= 0 && ttKeys[i] != key)
				i = (i + 1) & mask;
			ttKeys[i] = key;
			ttIds[i] = id;
		}

		int AddNode(const State& s)
		{
			Node n{};
			n.s = s;
			n.first = -1;
			int8_t status = 0;
			int16_t depth = 0;
			if (s.winner() != -1)
				status = 1;
			else
				SolveRace(s, status, depth);
			n.proven = status;
			n.solveDepth = depth;

			const int id = static_cast<int>(nodes.size());
			nodes.push_back(n);
			if (MCTS_USE_TT)
				TTInsert(s.m_key, id);
			return id;
		}

		/** Creates the child of the next unexpanded edge of @p node (or links it to an existing node). */
		int ExpandEdge(int node)
		{
			Node& n = nodes[node];
			const int e = n.first + n.expanded;
			State next = n.s;
			next.apply(edges[e].move);

			int child = MCTS_USE_TT ? TTFind(next.m_key) : -1;
			if (child < 0)
				child = AddNode(next);   // nodes has reserved capacity: `n` stays valid

			edges[e].child = child;
			++nodes[node].expanded;
			return e;
		}

		bool EnsureEdges(int node)
		{
			if (nodes[node].first >= 0)
				return true;
			if (edges.size() + MAX_MOVES > _maxEdges)
				return false;

			Move moves[MAX_MOVES];
			int score[MAX_MOVES];
			const int count = GenerateMoves(nodes[node].s, moves, score);

			double maxScore = -1e9;
			for (int i = 0; i < count; ++i)
				maxScore = std::max(maxScore, static_cast<double>(score[i]));
			double weight[MAX_MOVES], sum = 0;
			for (int i = 0; i < count; ++i)
			{
				const double s = std::min(static_cast<double>(score[i]), maxScore);
				weight[i] = std::exp((std::clamp(s, -5.0, 10.0) - std::clamp(maxScore, -5.0, 10.0)) / MCTS_PRIOR_T);
				sum += weight[i];
			}

			Node& n = nodes[node];
			n.first = static_cast<int>(edges.size());
			n.count = static_cast<int16_t>(count);
			n.expanded = 0;
			for (int i = 0; i < count; ++i)
				edges.push_back(Edge{ -1, static_cast<float>(weight[i] / sum), 0.0f, 0, moves[i] });
			return true;
		}

		static int Widen(int nodeVisits)
		{
			return 2 + static_cast<int>(MCTS_WIDEN * std::sqrt(static_cast<double>(nodeVisits)));
		}

		/** Keeps only what is reachable from @p newRoot (a graph walk, the tree may share nodes). */
		void Reroot(int newRoot)
		{
			const int n = static_cast<int>(nodes.size());
			std::vector<int> remap(n, -1);
			std::vector<int> order;
			order.reserve(n);
			remap[newRoot] = 0;
			order.push_back(newRoot);

			for (std::size_t q = 0; q < order.size(); ++q)
			{
				const Node& node = nodes[order[q]];
				for (int i = 0; i < node.expanded; ++i)
				{
					const int child = edges[node.first + i].child;
					if (child >= 0 && remap[child] < 0)
					{
						remap[child] = static_cast<int>(order.size());
						order.push_back(child);
					}
				}
			}

			std::vector<Node> keptNodes;
			std::vector<Edge> keptEdges;
			keptNodes.reserve(_maxNodes);
			keptEdges.reserve(_maxEdges);
			for (const int old : order)
			{
				Node node = nodes[old];
				if (node.first >= 0)
				{
					const int first = static_cast<int>(keptEdges.size());
					for (int i = 0; i < node.count; ++i)
					{
						Edge e = edges[node.first + i];
						if (e.child >= 0)
							e.child = remap[e.child];
						keptEdges.push_back(e);
					}
					node.first = first;
				}
				keptNodes.push_back(node);
			}

			nodes.swap(keptNodes);
			edges.swap(keptEdges);
			std::fill(ttIds.begin(), ttIds.end(), -1);
			if (MCTS_USE_TT)
				for (int i = 0; i < static_cast<int>(nodes.size()); ++i)
					TTInsert(nodes[i].s.m_key, i);
		}

		// ---------------------------------------------------------------- selection and backpropagation

		int SelectEdge(int node) const
		{
			const Node& n = nodes[node];
			const double sqrtN = std::sqrt(static_cast<double>(std::max(1, n.visits)));
			int best = -1;
			double bestScore = -1e18;

			for (int i = 0; i < n.expanded; ++i)
			{
				const int e = n.first + i;
				const Edge& edge = edges[e];
				const Node& c = nodes[edge.child];

				if (c.proven > 0)
					return e;          // a winning move: no need to look further
				if (c.proven < 0)
					continue;          // a losing move

				double q = c.visits > 0 ? c.wins / c.visits : 0.5;
				if (MCTS_USE_RAVE && edge.amafVisits > 0)
				{
					const double beta = std::sqrt(MCTS_RAVE_K / (3.0 * c.visits + MCTS_RAVE_K));
					q = (1.0 - beta) * q + beta * (edge.amafWins / edge.amafVisits);
				}
				const double score = q + _c * edge.p * sqrtN / (1.0 + c.visits);
				if (score > bestScore)
				{
					bestScore = score;
					best = e;
				}
			}
			return best;
		}

		static void AddMove(MoveSet& set, Move m) { set[m >> 6] |= 1ull << (m & 63); }
		static bool HasMove(const MoveSet& set, Move m) { return (set[m >> 6] >> (m & 63)) & 1; }

		/** @p reward is the value of the leaf for the player who moved into it. */
		void Backpropagation(double reward)
		{
			for (int k = static_cast<int>(path.size()) - 1; k >= 0; --k)
			{
				Node& n = nodes[path[k]];
				n.visits++;
				n.wins += static_cast<float>(reward);

				// RAVE: every move of this node that its player played later in the iteration gets the result
				if (MCTS_USE_RAVE && n.first >= 0)
				{
					const MoveSet& mine = played[n.s.m_turn];
					const float value = static_cast<float>(1.0 - reward);
					for (int i = 0; i < n.expanded; ++i)
					{
						Edge& e = edges[n.first + i];
						if (HasMove(mine, e.move))
						{
							e.amafVisits++;
							e.amafWins += value;
						}
					}
				}

				if (k > 0)
				{
					const Node& parent = nodes[path[k - 1]];
					AddMove(played[parent.s.m_turn], edges[pathEdge[k - 1]].move);
					if (n.proven != 0)
						Solve(path[k - 1], path[k]);
				}
				reward = 1.0 - reward;
			}
		}

		void Solve(int parent, int child)
		{
			Node& p = nodes[parent];
			const Node& c = nodes[child];
			if (c.proven > 0)
			{
				const int d = c.solveDepth + 1;
				if (p.proven == 0 || (p.proven < 0 && d < p.solveDepth))
				{
					p.proven = -1;
					p.solveDepth = static_cast<int16_t>(d);
				}
				return;
			}

			if (p.proven != 0 || p.first < 0 || p.expanded < p.count)
				return;
			// The tree only generates SOME walls: with walls in hand the move list is not complete
			if (p.s.m_wallsL[p.s.m_turn] > 0)
				return;

			int longest = 0;
			for (int i = 0; i < p.expanded; ++i)
			{
				const Node& other = nodes[edges[p.first + i].child];
				if (other.proven >= 0)
					return;
				longest = std::max<int>(longest, other.solveDepth);
			}
			p.proven = 1;
			p.solveDepth = static_cast<int16_t>(longest + 1);
		}

		static void SolveRace(const State& s, int8_t& status, int16_t& depth)
		{
			if (s.m_wallsL[0] != 0 || s.m_wallsL[1] != 0)
				return;
			const int me = s.m_turn, opp = me ^ 1;
			const int dMe = s.shortest(s.m_position[me], goalRow(me));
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

		// ---------------------------------------------------------------- move choice and time

		/** True when the most visited root move can no longer be overtaken before the deadline. */
		bool CannotChange(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point deadline,
			long iterations, const std::vector<uint64_t>* avoid) const
		{
			using namespace std::chrono;
			const Node& root = nodes[0];
			int best = -1, first = 0, second = 0;
			for (int i = 0; i < root.expanded; ++i)
			{
				const int child = edges[root.first + i].child;
				const int v = nodes[child].visits;
				if (v > first) { second = first; first = v; best = child; }
				else if (v > second) second = v;
			}
			if (best < 0 || root.expanded < root.count || nodes[best].proven != 0)
				return false;
			if (avoid && Repeats(best, *avoid))
				return false;

			// The visits inherited from the previous move (tree reuse) can be misleading: search at least 30 % of the time.
			// BestMove looks at every move with >= 90 % of the max visits, so the second must stay below that band.
			const auto now = steady_clock::now();
			const double elapsed = static_cast<double>(duration_cast<microseconds>(now - start).count()) + 1.0;
			const double left = static_cast<double>(duration_cast<microseconds>(deadline - now).count());
			const double remaining = iterations * left / elapsed;
			return elapsed >= 0.3 * (elapsed + left) && 0.9 * first - second > remaining;
		}

		int MoverDistance(int child) const
		{
			const State& s = nodes[child].s;
			const int mover = s.m_turn ^ 1;
			return s.shortest(s.m_position[mover], goalRow(mover));
		}

		bool Repeats(int child, const std::vector<uint64_t>& known) const
		{
			auto seen = [&known](uint64_t key)
				{
					return std::find(known.begin(), known.end(), key) != known.end();
				};

			if (seen(nodes[child].s.m_key))
				return true;
			const Node& n = nodes[child];
			int reply = -1;
			for (int i = 0; i < n.expanded; ++i)
			{
				const int r = edges[n.first + i].child;
				if (reply < 0 || nodes[r].visits > nodes[reply].visits)
					reply = r;
			}
			return reply >= 0 && seen(nodes[reply].s.m_key);
		}

		Move BestMove(const std::vector<uint64_t>* avoid) const
		{
			const Node& root = nodes[0];
			if (root.first < 0 || root.count == 0)
				return Move{};

			for (int pass = 0; pass < 2; ++pass)
			{
				auto allowed = [&](int child)
					{
						return pass == 1 || !avoid || nodes[child].proven > 0 || !Repeats(child, *avoid);
					};

				// 1. Proven win: the shortest one
				int bestEdge = -1, bestKey = INT_MIN, maxVisits = 0;
				for (int i = 0; i < root.expanded; ++i)
				{
					const Edge& e = edges[root.first + i];
					const Node& c = nodes[e.child];
					if (!allowed(e.child))
						continue;
					if (c.proven > 0)
					{
						const int key = INT_MAX - c.solveDepth;
						if (key > bestKey) { bestKey = key; bestEdge = root.first + i; }
					}
					else if (c.proven == 0)
						maxVisits = std::max(maxVisits, c.visits);
				}
				if (bestEdge >= 0)
					return edges[bestEdge].move;

				// 2. Unproven moves: among the most visited (>= 90 % of the max), the best static evaluation
				double bestEval = -1.0;
				for (int i = 0; i < root.expanded; ++i)
				{
					const Edge& e = edges[root.first + i];
					const Node& c = nodes[e.child];
					if (!allowed(e.child) || c.proven != 0 || c.visits < 0.9 * maxVisits)
						continue;
					const double v = Evaluate(c.s);
					if (v > bestEval) { bestEval = v; bestEdge = root.first + i; }
				}
				if (bestEdge >= 0)
					return edges[bestEdge].move;

				// 3. Everything loses: the longest loss, then the move that keeps our path shortest
				for (int i = 0; i < root.expanded; ++i)
				{
					const Edge& e = edges[root.first + i];
					if (!allowed(e.child) || nodes[e.child].proven >= 0)
						continue;
					const int key = nodes[e.child].solveDepth * 100 - MoverDistance(e.child);
					if (key > bestKey) { bestKey = key; bestEdge = root.first + i; }
				}
				if (bestEdge >= 0)
					return edges[bestEdge].move;
			}

			// Nothing expanded yet: the best move of the ordering
			return root.expanded < root.count ? edges[root.first + root.expanded].move : edges[root.first].move;
		}

		// ---------------------------------------------------------------- evaluation

		/** Value of @p s for the player who just moved, from distance maps indexed by player. */
		double EvaluateFrom(const State& s, const int8_t(*dist)[81]) const
		{
			const int me = s.m_turn, opp = me ^ 1;
			const double advantage = (dist[opp][s.m_position[opp]] - dist[me][s.m_position[me]]) + MCTS_TEMPO
				+ _wallWeight * (s.m_wallsL[me] - s.m_wallsL[opp]);
			return 1.0 / (1.0 + std::exp(_k * advantage));
		}

		double Evaluate(const State& s) const
		{
			int8_t dist[2][81];
			s.distMap(goalRow(0), dist[0]);
			s.distMap(goalRow(1), dist[1]);
			return EvaluateFrom(s, dist);
		}

		// ---------------------------------------------------------------- move generation

		static void EdgeSlots(uint64_t& h, uint64_t& v, int r, int c, int dir)
		{
			auto add = [](uint64_t& mask, int row, int col)
				{
					if (row >= 0 && row < 8 && col >= 0 && col < 8)
						mask |= 1ull << (row * 8 + col);
				};

			switch (dir)
			{
			case DirN: add(h, r - 1, c); add(h, r - 1, c - 1); break;
			case DirS: add(h, r, c);     add(h, r, c - 1);     break;
			case DirW: add(v, r, c - 1); add(v, r - 1, c - 1); break;
			default:   add(v, r, c);     add(v, r - 1, c);     break;
			}
		}

		/**
		 * Walks every shortest path from @p start (breadth first along the cells whose distance drops by 1).
		 * @p h / @p v receive the wall slots that cut at least one of these steps: a wall outside these masks
		 * cannot lengthen the path. @p nearH / @p nearV (optional) receive every slot around the cells
		 * reached in at most MCTS_DEF_STEPS steps.
		 */
		static void ShortestPaths(const State& s, int start, const int8_t* dist,
			uint64_t& h, uint64_t& v, uint64_t* nearH, uint64_t* nearV)
		{
			bool visited[81] = {};
			int queue[81], steps[81];
			int head = 0, tail = 0;
			queue[tail++] = start;
			steps[start] = 0;
			visited[start] = true;

			while (head < tail)
			{
				const int cell = queue[head++];
				if (nearH && steps[cell] <= MCTS_DEF_STEPS)
					for (int d = 0; d < 4; ++d)
						EdgeSlots(*nearH, *nearV, cell / 9, cell % 9, d);
				if (dist[cell] == 0)
					continue;

				for (int d = 0; d < 4; ++d)
				{
					if (!s.canStep(cell, d))
						continue;
					const int next = cell + DELTA[d];
					if (dist[next] != dist[cell] - 1)
						continue;
					EdgeSlots(h, v, cell / 9, cell % 9, d);
					if (!visited[next])
					{
						visited[next] = true;
						steps[next] = steps[cell] + 1;
						queue[tail++] = next;
					}
				}
			}
		}

		/** Full version (two BFS), used by the rollouts. */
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

		int GenerateMoves(const State& s, Move* out, int* score)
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
				cand[n++] = { pawn[i] / 9 == goalRow(me) ? 100 : dMe - distMe[pawn[i]], pawn[i] };

			if (s.m_wallsL[me] > 0)
			{
				uint64_t oppH = 0, oppV = 0, myH = 0, myV = 0, nearH = 0, nearV = 0;
				ShortestPaths(s, s.m_position[opp], distOpp, oppH, oppV, nullptr, nullptr);
				ShortestPaths(s, s.m_position[me], distMe, myH, myV,
					MCTS_DEFENSIVE ? &nearH : nullptr, MCTS_DEFENSIVE ? &nearV : nullptr);

				const int minScore = MCTS_DEFENSIVE ? 0 : MIN_WALL_SCORE;
				const uint64_t candH = oppH | (nearH & ~myH);
				const uint64_t candV = oppV | (nearV & ~myV);

				for (int orient = 0; orient < 2; ++orient)
				{
					for (uint64_t bits = orient ? candV : candH; bits; bits &= bits - 1)
					{
						const int slot = ctz64(bits);
						const Move wall = orient ? vMove(slot) : hMove(slot);
						if (!s.wallFree(wall))
							continue;

						// Only the paths the wall actually cuts need a new BFS
						State t = s;
						(orient ? t.m_verticalWalls : t.m_horizontalWalls) |= 1ull << slot;
						const bool cutsMe = (((orient ? myV : myH) >> slot) & 1) != 0;
						const bool cutsOpp = (((orient ? oppV : oppH) >> slot) & 1) != 0;
						const int a = cutsMe ? t.shortest(s.m_position[me], goalRow(me)) : dMe;
						const int b = cutsOpp ? t.shortest(s.m_position[opp], goalRow(opp)) : dOpp;
						if (a < 0 || b < 0)
							continue;   // illegal: it would close a path

						const int gain = (b - dOpp) - (a - dMe);
						if (gain >= minScore)
							cand[n++] = { gain > 0 ? gain : -1, wall };   // gain 0: after the backward pawn moves
					}
				}
			}

			std::sort(cand, cand + n, [](const Candidate& a, const Candidate& b)
				{
					return a.score > b.score;   // best first: the edges are expanded in this order
				});

			for (int i = 0; i < n; ++i)
			{
				out[i] = cand[i].move;
				score[i] = cand[i].score;
			}
			return n;
		}

		// ---------------------------------------------------------------- rollout

		bool RolloutWall(State& sim, int8_t(*dist)[81], Move& placed) const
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

				for (int orient = 0; orient < 2; ++orient)
				{
					for (uint64_t bits = orient ? v : h; bits; bits &= bits - 1)
					{
						const Move wall = orient ? vMove(ctz64(bits)) : hMove(ctz64(bits));
						if (WallScore(sim, wall, dMe, dOpp) < MIN_WALL_SCORE)
							continue;

						sim.apply(wall);
						sim.distMap(goalRow(0), dist[0]);
						sim.distMap(goalRow(1), dist[1]);
						placed = wall;
						return true;
					}
				}
				return false;
			}
			return false;
		}

		/** Value for the player who moved into @p nodeState. Records the moves played (RAVE). */
		double Rollout(const State& nodeState, const int8_t(*startDist)[81])
		{
			const int justMovedPlayer = nodeState.m_turn ^ 1;

			State sim = nodeState;
			Move pawn[5];
			int8_t dist[2][81];
			std::memcpy(dist, startDist, sizeof(dist));

			const int maxPlies = MCTS_ROLLOUT_PLIES > 0 ? MCTS_ROLLOUT_PLIES : MAX_PLIES;
			int plies = 0;
			for (; plies < maxPlies && sim.winner() == -1; ++plies)
			{
				const int me = sim.m_turn;

				Move wall;
				if (sim.m_wallsL[me] > 0 && NextRand(100) < WALL_PERCENT && RolloutWall(sim, dist, wall))
				{
					AddMove(played[me], wall);
					continue;
				}

				const int count = sim.pawnMoves(pawn);
				Move chosen = pawn[0];
				// No wall left on either side: the race is deterministic, a random step only adds noise
				const bool race = sim.m_wallsL[0] == 0 && sim.m_wallsL[1] == 0;
				if (race || NextRand(100) < GREEDY_PERCENT)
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
				AddMove(played[me], chosen);
				sim.apply(chosen);
			}

			const int w = sim.winner();
			if (w != -1)
			{
				const double margin = 0.5 * std::pow(0.98, plies);
				return (w == justMovedPlayer) ? 0.5 + margin : 0.5 - margin;
			}

			// Cut short: the static evaluation of the position reached
			const double v = EvaluateFrom(sim, dist);   // for the player who moved last in the simulation
			return ((sim.m_turn ^ 1) == justMovedPlayer) ? v : 1.0 - v;
		}

		uint32_t NextRand(uint32_t maxExclusive)
		{
			_rngState ^= _rngState << 13;
			_rngState ^= _rngState >> 7;
			_rngState ^= _rngState << 17;
			return static_cast<uint32_t>(((_rngState >> 32) * static_cast<uint64_t>(maxExclusive)) >> 32);
		}
	};
}