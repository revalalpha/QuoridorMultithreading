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
	/**
	 * @brief Monte-Carlo tree search engine for one player, kept alive for a whole game.
	 *
	 * Typical use (see main.cpp):
	 *  1. build it on the current position;
	 *  2. call SearchForTime() to get a move;
	 *  3. call Advance() after EVERY move played on the board (ours and the opponent's), so that the
	 *     part of the tree that is still useful is kept for the next search.
	 *
	 * The tree is stored in two pools: `nodes` (one per position) and `edges` (one per generated move,
	 * the moves of a node being contiguous). With the transposition table, two move orders that reach the
	 * same position share the same node, so the "tree" is in fact a graph (it can even contain cycles).
	 *
	 * Point of view convention used everywhere: the statistics of a node (`wins`, `proven`) are those of the
	 * player who just MOVED INTO that node, i.e. the player who chose it from its parent.
	 *
	 * @tparam MAX_MOVES Maximum number of moves generated for one position (5 pawn moves + 128 walls).
	 */
	template<std::size_t MAX_MOVES = 133>
	class MCTS
	{
		static_assert(MAX_MOVES >= 5 + 128);

	public:
		/**
		 * @brief Builds the engine and its memory pools, with @p rootState as the root.
		 *
		 * The pools are reserved once here: no allocation happens during the search. The exploration
		 * constant, K and the wall weight receive a small random variation (MCTS_PERSONALITY), so two
		 * engines do not play exactly the same games.
		 *
		 * @param rootState Position to search from.
		 * @param maxNodes  Capacity of the node pool. The edge pool holds 10 times more entries and the
		 *                  transposition table twice as many slots (rounded up to a power of two).
		 *                  Memory used: about 60 MB with the default value.
		 */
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

		/**
		 * @brief Plays @p m on the root and keeps the part of the graph that is still reachable.
		 *
		 * Must be called after every move played in the game, by either player. If @p m was explored, its
		 * subtree becomes the new root (Reroot()); otherwise the search restarts from an empty tree (Reset()).
		 *
		 * @param m A move that is legal in the current root position.
		 */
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

		/**
		 * @brief Runs one search iteration: selection, expansion, evaluation, backpropagation.
		 *
		 *  - Selection: from the root, follows SelectEdge() while the nodes are already expanded.
		 *    Progressive widening (Widen()) decides when a node gets a new child instead.
		 *  - Expansion: creates (or finds in the transposition table) the child of the next untried move.
		 *  - Evaluation: MCTS_MIX * Rollout() + (1 - MCTS_MIX) * static evaluation, both computed from the
		 *    same two distance maps. A proven node gives 1 or 0 directly.
		 *  - Backpropagation(): updates every node of the path, plus the RAVE statistics.
		 *
		 * If the descent meets a node already on its path (a cycle), it stops and evaluates the current node.
		 */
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

		/**
		 * @brief Searches until the time budget is spent (or the root is proven) and returns the move to play.
		 *
		 * @param budgetMs Time allowed for this move, in milliseconds.
		 * @param marginMs Safety margin kept unused; -1 means max(20, budgetMs / 20).
		 * @param avoid    Zobrist keys of the positions already seen in the game (may be null). Moves that
		 *                 lead back to one of them are avoided when another choice exists (see BestMove()).
		 * @return The chosen move. With a single generated move, it is returned at once without searching.
		 *
		 * @note With MCTS_EARLY_STOP, the search also ends when the best move can no longer change
		 *       (CannotChange()). This only saves time: useful with a global clock, not with a fixed budget per move.
		 */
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

		/**
		 * @brief Number of iterations run by the last call to SearchForTime() (for logs and benchmarks).
		 */
		long LastIterations() const { return _lastIterations; }

	private:
		/**
		 * @brief One position of the search graph.
		 *
		 * `wins` / `visits` is the average result for the player who moved into this node.
		 * `proven` comes from the solver: terminal positions, SolveRace() and Solve().
		 */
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

		/**
		 * @brief One generated move of a node, and the child it leads to once expanded.
		 *
		 * The move and its prior live on the edge, not on the child: with transpositions a child can be
		 * reached from several parents, by different moves.
		 */
		struct Edge
		{
			int child;        // node reached, -1 while not expanded
			float p;          // prior probability (softmax of the move-ordering score)
			float amafWins;   // RAVE statistics, from the point of view of the player who plays this move
			int amafVisits;
			Move move;
		};

		/**
		 * @brief Set of moves, one bit per move value (0..208); used to collect the moves of an iteration for RAVE.
		 */
		using MoveSet = std::array<uint64_t, 4>;   // one bit per move value (0..208)

		static constexpr int MAX_PLIES = 200;
		static constexpr int GREEDY_PERCENT = 80;
		static constexpr int WALL_PERCENT = 0;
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

		/**
		 * @brief Returns @p base with a random variation of +-MCTS_PERSONALITY (drawn once per engine).
		 */
		double Vary(double base)
		{
			return base * (1.0 + MCTS_PERSONALITY * (2.0 * NextRand(1000) / 999.0 - 1.0));
		}

		/**
		 * @brief Empties the graph and the transposition table, then creates the root on @p s.
		 *
		 * @note Clears the whole transposition table (2 MB with the default size).
		 */
		void Reset(const State& s)
		{
			nodes.clear();
			edges.clear();
			std::fill(ttIds.begin(), ttIds.end(), -1);
			AddNode(s);
		}

		/**
		 * @brief Looks for the node of a position in the transposition table (open addressing, linear probing).
		 * @param key Zobrist key of the position.
		 * @return The node index, or -1 if the position is not in the graph.
		 */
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

		/**
		 * @brief Records that the position @p key is node @p id (overwrites an existing entry with the same key).
		 */
		void TTInsert(uint64_t key, int id)
		{
			const std::size_t mask = ttKeys.size() - 1;
			std::size_t i = key & mask;
			while (ttIds[i] >= 0 && ttKeys[i] != key)
				i = (i + 1) & mask;
			ttKeys[i] = key;
			ttIds[i] = id;
		}

		/**
		 * @brief Appends a new node for @p s to the pool, with no move generated yet.
		 *
		 * A finished game is marked as won for the player who just moved; a pure race (no wall left on either
		 * side) may be solved at once by SolveRace().
		 *
		 * @return Index of the new node. The pool is reserved, so references to other nodes stay valid.
		 */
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

		/**
		 * @brief Expands the next untried move of @p node (the moves are sorted best first).
		 *
		 * The resulting position is first looked up in the transposition table: if it already exists, the edge
		 * points to that node instead of creating a duplicate.
		 *
		 * @return Index of the expanded edge.
		 */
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

		/**
		 * @brief Generates the moves of @p node if not done yet, and turns their scores into priors.
		 *
		 * The move-ordering score of GenerateMoves() goes through a softmax of temperature MCTS_PRIOR_T
		 * (scores clamped to [-5, 10]); the result is the prior probability used by PUCT in SelectEdge().
		 *
		 * @return false if the edge pool is full (the node then stays a leaf), true otherwise.
		 */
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

		/**
		 * @brief Progressive widening: number of children a node may have after @p nodeVisits visits.
		 * @return 2 + MCTS_WIDEN * sqrt(nodeVisits). The best moves are expanded first, the others only
		 *         once the node has been visited enough.
		 */
		static int Widen(int nodeVisits)
		{
			return 2 + static_cast<int>(MCTS_WIDEN * std::sqrt(static_cast<double>(nodeVisits)));
		}

		/**
		 * @brief Makes @p newRoot the root and drops every node that is no longer reachable from it.
		 *
		 * Walks the graph from @p newRoot (breadth first, so cycles and shared nodes are handled), copies the
		 * kept nodes and their edges into fresh pools with new indices, then rebuilds the transposition table.
		 *
		 * @param newRoot Index of the node of the new current position.
		 */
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

		/**
		 * @brief Chooses which expanded child of @p node the descent follows (PUCT + RAVE).
		 *
		 * score = Q + c * prior * sqrt(N) / (1 + n), where:
		 *  - Q mixes the real average result of the child and its RAVE average, with
		 *    beta = sqrt(K / (3 n + K)): RAVE dominates while the child has few visits;
		 *  - prior comes from the move ordering (EnsureEdges()), N and n are the visits of the node and the child.
		 * A child proven won is returned at once; a child proven lost is skipped.
		 *
		 * @return Index of the chosen edge, or -1 if every expanded child is proven lost.
		 */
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

		/**
		 * @brief Adds @p m to @p set.
		 */
		static void AddMove(MoveSet& set, Move m) { set[m >> 6] |= 1ull << (m & 63); }
		/**
		 * @brief Tells whether @p m is in @p set.
		 */
		static bool HasMove(const MoveSet& set, Move m) { return (set[m >> 6] >> (m & 63)) & 1; }

		/**
		 * @brief Sends the result of the iteration back up the path, from the leaf to the root.
		 *
		 * At each node: visits + 1, wins + reward, then the point of view flips (reward = 1 - reward) for the
		 * parent. RAVE: each move of the node that its player played LATER in the iteration (in the path or the
		 * rollout) is credited with the result. A proven child is passed to Solve() for its parent.
		 *
		 * @param reward Value of the leaf for the player who moved into it, in [0, 1].
		 */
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

		/**
		 * @brief Propagates a proven result from @p child to @p parent (MCTS-Solver).
		 *
		 *  - Child won by its mover: the parent's side to move has a winning move, so the parent is lost for
		 *    the player who moved into it (keeping the shortest win).
		 *  - Every child lost: the parent is won, but only if ALL legal moves were generated, i.e. the player to
		 *    move has no wall left (the generator skips many walls, so with walls in hand nothing is concluded).
		 */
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

		/**
		 * @brief Solves a pure race (no wall left on either side) when the gap in distance is large.
		 *
		 * Margins of 3 and 4 steps leave room for the tempo gained or lost when the pawns jump over each other.
		 *
		 * @param[out] status -1 if the side to move wins, 1 if it loses, unchanged (0) when the race is close.
		 * @param[out] depth  Number of plies until the end of the game, for the shortest-win / longest-loss choice.
		 */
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

		/**
		 * @brief Early stop test: true when the most visited root move can no longer be overtaken.
		 *
		 * The remaining iterations are estimated from the speed so far. The second move must stay out of the
		 * 90 % band used by BestMove(), and at least 30 % of the budget must be spent, because the visits
		 * inherited from the previous move (tree reuse) can be misleading. Never stops while root moves are
		 * still untried, while the best move is proven, or while it repeats a position of the game.
		 */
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

		/**
		 * @brief Shortest-path length of the player who moved into @p child (tie-break between losing moves).
		 */
		int MoverDistance(int child) const
		{
			const State& s = nodes[child].s;
			const int mover = s.m_turn ^ 1;
			return s.shortest(s.m_position[mover], goalRow(mover));
		}

		/**
		 * @brief Tells whether playing towards @p child goes back to an already seen position.
		 *
		 * Checks the position of @p child and the position after the opponent's most visited reply, so that
		 * two-move back-and-forth loops are also detected.
		 *
		 * @param known Zobrist keys of the positions of the game so far.
		 */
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

		/**
		 * @brief Chooses the move to play at the root, once the search is over.
		 *
		 * Order of preference, first among the moves that do not repeat a position, then among all of them:
		 *  1. a proven win, the shortest one;
		 *  2. an unproven move: among those with at least 90 % of the maximum visits (statistically tied),
		 *     the one with the best static evaluation. Without this, when every move wins (or every move
		 *     loses) the visits are flat and the pawn wanders back and forth;
		 *  3. everything is lost: the longest loss, then the move that keeps our own path shortest.
		 *
		 * @param avoid Keys of the positions already seen in the game (may be null).
		 */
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

		/**
		 * @brief Static evaluation of @p s, for the player who just moved (the one NOT to move).
		 *
		 * advantage (in tempi, for the side to move) = opponent distance - own distance + MCTS_TEMPO
		 *                                            + wall weight * (own walls - opponent walls);
		 * result = 1 / (1 + exp(K * advantage)), a win probability in ]0, 1[.
		 *
		 * @param dist Distance maps indexed by PLAYER: dist[p] = distances to the goal row of player p.
		 */
		double EvaluateFrom(const State& s, const int8_t(*dist)[81]) const
		{
			const int me = s.m_turn, opp = me ^ 1;
			const double advantage = (dist[opp][s.m_position[opp]] - dist[me][s.m_position[me]]) + MCTS_TEMPO
				+ _wallWeight * (s.m_wallsL[me] - s.m_wallsL[opp]);
			return 1.0 / (1.0 + std::exp(_k * advantage));
		}

		/**
		 * @brief Same as EvaluateFrom(), computing the two distance maps itself (two BFS).
		 */
		double Evaluate(const State& s) const
		{
			int8_t dist[2][81];
			s.distMap(goalRow(0), dist[0]);
			s.distMap(goalRow(1), dist[1]);
			return EvaluateFrom(s, dist);
		}

		// ---------------------------------------------------------------- move generation

		/**
		 * @brief Adds to @p h / @p v the (up to two) wall slots that block the step from cell (@p r, @p c)
		 *        in direction @p dir.
		 *
		 * A wall is 2 cells long, so a given step between two cells can be cut by two different slots.
		 * Slots outside the 8x8 grid are ignored.
		 */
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

		/**
		 * @brief Gain of a wall for the player to move: opponent's lengthening - own lengthening.
		 *
		 * Full version, with two BFS; used by the rollouts. GenerateMoves() has a faster inline version that
		 * only recomputes the paths the wall actually cuts.
		 *
		 * @return The gain in steps, or INT_MIN if the wall cannot be placed or would close a path.
		 */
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

		/**
		 * @brief Generates the moves searched for @p s, sorted from the most to the least promising.
		 *
		 * Pawn moves: all of them. Score = steps gained towards the goal (-1, 0 or 1, 2 for a jump),
		 * 100 for a winning move.
		 *
		 * Walls (if the player has some left), score = gain (see WallScore()):
		 *  - offensive: the slots that cut one of the opponent's shortest paths (ShortestPaths());
		 *  - defensive (MCTS_DEFENSIVE): the slots around our own shortest paths, up to MCTS_DEF_STEPS steps
		 *    ahead, that do not cut them. Placing one takes a slot the opponent would need to block us.
		 * With MCTS_DEFENSIVE, walls of gain 0 are kept with score -1, so they come after the useful moves.
		 * Most other walls are never generated: this is what keeps the branching factor small.
		 *
		 * @param[out] out   The moves (at least MAX_MOVES entries).
		 * @param[out] score Their move-ordering scores, same order.
		 * @return The number of moves.
		 */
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

		/**
		 * @brief Rollout policy for walls: tries to block the opponent's next step on his shortest path.
		 *
		 * Only the first step of one shortest path is tried. The wall is placed only if its gain is at least
		 * MIN_WALL_SCORE; the distance maps are then recomputed.
		 *
		 * @param[in,out] sim    Simulated position, modified if a wall is placed.
		 * @param[in,out] dist   Distance maps indexed by player, kept up to date.
		 * @param[out]    placed The wall placed.
		 * @return true if a wall was placed.
		 */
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

		/**
		 * @brief Plays a short random game from @p nodeState and returns its value.
		 *
		 * Policy at each ply: WALL_PERCENT % chance to try RolloutWall(), otherwise a pawn step, greedy along
		 * the shortest path GREEDY_PERCENT % of the time and random otherwise (always greedy when nobody has
		 * walls left: the race is then deterministic). The game stops after MCTS_ROLLOUT_PLIES plies.
		 * Every move played is recorded in `played` for RAVE.
		 *
		 * @param startDist Distance maps of @p nodeState, indexed by player (already computed by the caller).
		 * @return For the player who moved into @p nodeState: 0.5 +- 0.5 * 0.98^plies if the game ended (a
		 *         quick win is worth more than a slow one), otherwise the static evaluation of the position reached.
		 */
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

		/**
		 * @brief Fast pseudo-random number (xorshift64) in [0, @p maxExclusive).
		 *
		 * Uses a multiplication instead of a modulo to map the random value to the range.
		 */
		uint32_t NextRand(uint32_t maxExclusive)
		{
			_rngState ^= _rngState << 13;
			_rngState ^= _rngState >> 7;
			_rngState ^= _rngState << 17;
			return static_cast<uint32_t>(((_rngState >> 32) * static_cast<uint64_t>(maxExclusive)) >> 32);
		}
	};
}