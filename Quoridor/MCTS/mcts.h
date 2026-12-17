// mcts.h - Multithreaded Monte-Carlo Tree Search for Quoridor (shared graph, "tree parallelism").
//
// Search features (ported from the single-threaded edge version):
//   1. Distance maps computed once per leaf, shared by the evaluation and the rollout
//   2. Short heuristic rollouts (MCTS_ROLLOUT_PLIES), finished by the static evaluation
//   3. PUCT selection: the move-ordering score becomes a prior probability (softmax)
//   4. RAVE / AMAF: statistics of a move shared with every place it was played later in the iteration
//   5. Transposition table: positions reached by different move orders share one node (the tree is a graph)
//   6. MCTS-Solver + SolveRace (pure races solved at once)
//   7. Time management: early stop when the most visited move can no longer be caught up
//   8. Wall generation: offensive walls on every shortest path of the opponent (including gain 0),
//      and defensive walls next to our own path
//
// Standard C++ synchronization primitives used:
//   std::thread             : persistent worker pool (created once, reused for every move)
//   std::condition_variable : m_cvStart wakes the workers; m_cvDone wakes the main thread
//   std::mutex              : 256 striped mutexes (node id & 255).
//                             - ExpandEdge (add a child): try_lock only, never waits
//                             - Solve (proof propagation): blocking lock, but no thread ever holds
//                               two locks at once -> no deadlock possible
//   std::atomic             : statistics, publication of nodes / edges, lock-free transposition table
//
// Design:
//   * Three preallocated pools: nodes, edges (the moves of a node are contiguous edges) and the transposition
//     table. Nothing is reallocated during a search, so indices stay valid while several threads read the graph.
//   * Publication:
//       - a node's edges are published by a release store on `first` (EnsureEdges);
//       - an edge's child is published by a release store on the parent's `expanded` (ExpandEdge);
//       - a new node is published by a release store on its transposition-table slot (TTFindOrAdd).
//     Readers always use acquire loads, so they see fully initialised data.
//   * The graph has no parent pointers: each worker keeps its own path (root first) for the backpropagation,
//     the RAVE update and the virtual loss.
//   * Virtual loss: when a thread descends into a node it adds 1 "visit without win" on it, which steers
//     the other threads towards different branches. It is removed during backpropagation.
//   * Transposition table: open addressing, lock-free. A free slot is claimed with a CAS (-1 -> -2), the node
//     is created, then the slot is published. A thread that meets a claimed slot yields until it is published
//     (the owner never waits on anything, so this always terminates).
//   * Each worker has its own RNG, path, RAVE move sets and iteration counter (64-byte aligned).
//   * BestMove / Advance / Reroot run only when every worker has finished (single-threaded).
//
// Point of view convention used everywhere: the statistics of a node (`wins`, `proven`) are those of the
// player who just MOVED INTO that node.

#pragma once
#include "../Rules/quoridor.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <thread>
#include <utility>
#include <vector>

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
		/**
		 * @param rootState   Position to search from.
		 * @param workerCount Number of search threads (clamped to [1, hardware_concurrency]).
		 *                    The calling thread is worker 0.
		 * @param maxNodes    Capacity of the node pool, shared by ALL threads. The edge pool holds 10 times more
		 *                    entries and the transposition table twice as many slots (rounded up to a power of 2).
		 *                    Memory is committed by the OS only when a slot is first written.
		 */
		explicit MCTS(const State& rootState, int workerCount = 1, std::size_t maxNodes = 500000)
			: m_maxNodes(maxNodes), m_maxEdges(maxNodes * 10),
			m_nodes(maxNodes), m_edges(maxNodes * 10)
		{
			std::random_device rd;
			uint64_t seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^ rootState.m_key;
			if (seed == 0)
				seed = 0x9E3779B97F4A7C15ull;

			uint64_t rng = seed;
			m_c = Vary(MCTS_PUCT, rng);
			m_k = Vary(MCTS_K, rng);
			m_wallWeight = Vary(MCTS_WALL_WEIGHT, rng);

			std::size_t size = 1;
			while (size < 2 * m_maxNodes)
				size <<= 1;
			m_tt = std::make_unique<TTSlot[]>(size);
			m_ttMask = size - 1;

			const int available = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
			m_workerCount = std::clamp(workerCount, 1, available);
			m_workers = std::make_unique<Worker[]>(m_workerCount);
			for (int i = 0; i < m_workerCount; ++i)
			{
				m_workers[i].rng = splitmix64(seed) | 1ull;
				m_workers[i].path.reserve(256);
				m_workers[i].pathEdge.reserve(256);
			}

			Reset(rootState);

			// The calling thread is worker 0; the pool holds the other workerCount - 1 threads.
			for (int i = 1; i < m_workerCount; ++i)
				m_threads.emplace_back([this, i] { PoolLoop(i); });
		}

		~MCTS()
		{
			{
				std::lock_guard<std::mutex> lk(m_poolMutex);
				m_quit = true;
			}
			m_cvStart.notify_all();
			for (auto& t : m_threads)
				t.join();
		}

		MCTS(const MCTS&) = delete;
		MCTS& operator=(const MCTS&) = delete;

		int Workers() const { return m_workerCount; }

		/// Total iterations run by all workers since the engine was built.
		uint64_t Iterations() const
		{
			uint64_t total = 0;
			for (int i = 0; i < m_workerCount; ++i)
				total += m_workers[i].iterations.load(std::memory_order_relaxed);
			return total;
		}

		/// Iterations run (all workers together) by the last call to SearchForTime().
		uint64_t LastIterations() const { return m_lastIterations; }

		std::size_t NodeCount() const { return Size(); }

		/**
		 * @brief Plays @p m on the root and keeps the part of the graph that is still reachable.
		 * Single-threaded: call it between two searches, after EVERY move played (ours and the opponent's).
		 */
		void Advance(Move m)
		{
			State next = m_nodes[0].s;
			next.apply(m);

			const Node& root = m_nodes[0];
			const int first = root.first.load(std::memory_order_relaxed);
			if (first >= 0)
			{
				const int ex = root.expanded.load(std::memory_order_relaxed);
				for (int i = 0; i < ex; ++i)
				{
					const Edge& e = m_edges[first + i];
					if (e.move == m && e.child >= 0 && m_nodes[e.child].s.m_key == next.m_key)
					{
						Reroot(e.child);
						return;
					}
				}
			}
			Reset(next);
		}

		void RootStats(std::vector<std::pair<Move, int>>& out) const
		{
			const Node& root = m_nodes[0];
			const int first = root.first.load(std::memory_order_relaxed);
			if (first < 0)
				return;
			const int ex = root.expanded.load(std::memory_order_relaxed);
			for (int i = 0; i < ex; ++i)
			{
				const Edge& e = m_edges[first + i];
				out.emplace_back(e.move, m_nodes[e.child].visits.load(std::memory_order_relaxed));
			}
		}

		/**
		 * @brief Runs every worker on the SAME graph until the deadline (or the root is proven, or the best
		 *        move can no longer change), then returns the move to play.
		 *
		 * @param budgetMs Time allowed for this move, in milliseconds.
		 * @param marginMs Safety margin kept unused; -1 means max(20, budgetMs / 20).
		 * @param avoid    Zobrist keys of the positions already seen in the game (may be null).
		 */
		Move SearchForTime(int budgetMs, int marginMs = -1, const std::vector<uint64_t>* avoid = nullptr)
		{
			const auto start = clock_t_::now();
			const int margin = (marginMs >= 0) ? marginMs : std::max(20, budgetMs / 20);
			const auto deadline = start + std::chrono::milliseconds(std::max(1, budgetMs - margin));

			EnsureEdges(0);
			const Node& root = m_nodes[0];
			const int rootFirst = root.first.load(std::memory_order_relaxed);
			if (rootFirst >= 0 && root.count == 1)   // a single legal move in the list: nothing to think about
			{
				m_lastIterations = 0;
				return m_edges[rootFirst].move;
			}

			// Read by worker 0 only (the calling thread), in CannotChange()
			m_searchStart = start;
			m_searchDeadline = deadline;
			m_avoid = avoid;
			m_startIterations = Iterations();
			m_stop.store(false, std::memory_order_relaxed);

			if (m_workerCount > 1)
			{
				{
					std::lock_guard<std::mutex> lk(m_poolMutex);
					m_deadline = deadline;
					m_running = m_workerCount - 1;
					++m_generation;
				}
				m_cvStart.notify_all();
			}

			WorkerLoop(m_workers[0], deadline, true);

			if (m_workerCount > 1)
			{
				std::unique_lock<std::mutex> lk(m_poolMutex);
				m_cvDone.wait(lk, [this] { return m_running == 0; });
			}

			m_lastIterations = Iterations() - m_startIterations;
			return BestMove(avoid);
		}

	private:
		using clock_t_ = std::chrono::steady_clock;
		using MoveSet = std::array<uint64_t, 4>;   // one bit per move value (0..208), for RAVE

		/**
		 * @brief One position of the search graph. 64-byte aligned: no false sharing between two nodes.
		 */
		struct alignas(64) Node
		{
			State s;
			std::atomic<int64_t> wins;        // fixed point (SCALE), for the player who moved INTO the node
			std::atomic<int> visits;
			std::atomic<int> virtualLoss;
			std::atomic<int> first;           // first edge in the edge pool, -1 while not generated (release store)
			std::atomic<int16_t> expanded;    // edges [first, first + expanded) have a child; written under the node's lock
			int16_t count;                    // number of generated moves; immutable once `first` is published
			std::atomic<int16_t> solveDepth;
			std::atomic<int8_t> proven;       // > 0: won for the player who moved into the node, < 0: lost, 0: unknown
			std::atomic<bool> generating;     // true once a thread started building this node's edges
		};
		static_assert(sizeof(Node) == 64, "Node must fit in one cache line (State is 32 bytes)");

		/**
		 * @brief One generated move of a node, and the child it leads to once expanded.
		 * The move and its prior live on the edge: with transpositions a child can have several parents.
		 */
		struct Edge
		{
			int child;                        // published by the parent's `expanded` (release); -1 while not expanded
			float p;                          // prior probability (softmax of the move-ordering score), immutable
			std::atomic<int64_t> amafWins;    // RAVE, fixed point, from the point of view of the player who plays this move
			std::atomic<int> amafVisits;
			Move move;
		};

		/// Plain copy of a node, used by Reroot() to move nodes around.
		struct NodeData
		{
			State s;
			int64_t wins;
			int visits;
			int first;
			int16_t expanded, count, solveDepth;
			int8_t proven;
		};

		struct TTSlot
		{
			std::atomic<uint64_t> key{ 0 };
			std::atomic<int> id{ -1 };        // TT_EMPTY, TT_BUSY, or a node index
		};

		struct alignas(64) Worker
		{
			uint64_t rng = 1;
			std::atomic<uint64_t> iterations{ 0 };   // written by its owner only
			std::vector<int> path;                   // nodes visited by the current iteration, root first
			std::vector<int> pathEdge;               // pathEdge[i] leads from path[i] to path[i + 1]
			MoveSet played[2]{};                     // moves played by each player below the node being backed up
		};

		struct alignas(64) PaddedMutex
		{
			std::mutex m;
		};

		// Raw storage: memory is committed by the OS only when a slot is first written.
		template<class T>
		class Pool
		{
		public:
			explicit Pool(std::size_t n) : m_p(static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{ alignof(T) })))
			{
			}
			~Pool() { ::operator delete(m_p, std::align_val_t{ alignof(T) }); }
			Pool(const Pool&) = delete;
			Pool& operator=(const Pool&) = delete;
			T& operator[](std::size_t i) { return m_p[i]; }
			const T& operator[](std::size_t i) const { return m_p[i]; }
		private:
			T* m_p;
		};

		static constexpr int MAX_PLIES = 200;
		static constexpr int GREEDY_PERCENT = 80;
		static constexpr int WALL_PERCENT = 0;
		static constexpr int MIN_WALL_SCORE = 1;
		static constexpr int LOCKS = 256;
		static constexpr int64_t SCALE = 1 << 16;
		static constexpr int TT_EMPTY = -1;
		static constexpr int TT_BUSY = -2;

		const std::size_t m_maxNodes;
		const std::size_t m_maxEdges;

		Pool<Node> m_nodes;
		Pool<Edge> m_edges;
		std::atomic<int> m_nodeCount{ 0 };    // may overshoot m_maxNodes: always read through Size()
		std::atomic<int> m_edgeCount{ 0 };    // may overshoot m_maxEdges
		std::unique_ptr<TTSlot[]> m_tt;
		std::size_t m_ttMask = 0;
		std::array<PaddedMutex, LOCKS> m_locks;

		// constant after construction => read without synchronisation
		double m_c;
		double m_k;
		double m_wallWeight;

		// workers and thread pool
		int m_workerCount = 1;
		std::unique_ptr<Worker[]> m_workers;
		std::vector<std::thread> m_threads;
		std::mutex m_poolMutex;
		std::condition_variable m_cvStart, m_cvDone;
		uint64_t m_generation = 0;
		int m_running = 0;
		bool m_quit = false;
		clock_t_::time_point m_deadline;

		// current search (written before the workers start, read by worker 0 only)
		std::atomic<bool> m_stop{ false };
		clock_t_::time_point m_searchStart, m_searchDeadline;
		const std::vector<uint64_t>* m_avoid = nullptr;
		uint64_t m_startIterations = 0;
		uint64_t m_lastIterations = 0;

		// ---------------------------------------------------------------- helpers

		std::size_t Size() const
		{
			return std::min<std::size_t>(static_cast<std::size_t>(m_nodeCount.load(std::memory_order_relaxed)), m_maxNodes);
		}

		bool NodesFull() const
		{
			return m_nodeCount.load(std::memory_order_relaxed) >= static_cast<int>(m_maxNodes);
		}

		std::mutex& LockOf(int node)
		{
			return m_locks[static_cast<unsigned>(node) & (LOCKS - 1)].m;
		}

		static uint32_t NextRand(uint64_t& state, uint32_t maxExclusive)
		{
			state ^= state << 13;
			state ^= state >> 7;
			state ^= state << 17;
			return static_cast<uint32_t>(((state >> 32) * static_cast<uint64_t>(maxExclusive)) >> 32);
		}

		static double Vary(double base, uint64_t& rng)
		{
			return base * (1.0 + MCTS_PERSONALITY * (2.0 * NextRand(rng, 1000) / 999.0 - 1.0));
		}

		static void AddMove(MoveSet& set, Move m) { set[m >> 6] |= 1ull << (m & 63); }
		static bool HasMove(const MoveSet& set, Move m) { return (set[m >> 6] >> (m & 63)) & 1; }

		// ---------------------------------------------------------------- thread pool

		void PoolLoop(int index)
		{
			uint64_t seen = 0;
			for (;;)
			{
				clock_t_::time_point deadline;
				{
					std::unique_lock<std::mutex> lk(m_poolMutex);
					m_cvStart.wait(lk, [&] { return m_quit || m_generation != seen; });
					if (m_quit)
						return;
					seen = m_generation;
					deadline = m_deadline;
				}

				WorkerLoop(m_workers[index], deadline, false);

				{
					std::lock_guard<std::mutex> lk(m_poolMutex);
					if (--m_running == 0)
						m_cvDone.notify_one();
				}
			}
		}

		// The master (worker 0) also runs the early-stop test and raises m_stop for everybody.
		void WorkerLoop(Worker& w, clock_t_::time_point deadline, bool master)
		{
			uint64_t local = 0;
			do
			{
				RunIteration(w);
				w.iterations.fetch_add(1, std::memory_order_relaxed);
				if (MCTS_EARLY_STOP && master && (++local & 127) == 0 && CannotChange())
					m_stop.store(true, std::memory_order_relaxed);
			} while (!m_stop.load(std::memory_order_relaxed)
				&& m_nodes[0].proven.load(std::memory_order_relaxed) == 0
				&& clock_t_::now() < deadline);
		}

		// ---------------------------------------------------------------- graph management

		/// Empties the graph and the transposition table, then creates the root (node 0) on @p s. Single-threaded.
		void Reset(const State& s)
		{
			m_nodeCount.store(0, std::memory_order_relaxed);
			m_edgeCount.store(0, std::memory_order_relaxed);
			ClearTT();
			if (MCTS_USE_TT)
				TTFindOrAdd(s);
			else
				AddNode(s);
		}

		void ClearTT()
		{
			for (std::size_t i = 0; i <= m_ttMask; ++i)
				m_tt[i].id.store(TT_EMPTY, std::memory_order_relaxed);
		}

		/**
		 * @brief Returns the node of position @p s, creating it if it is not in the graph yet. Lock-free.
		 * @return The node index, or -1 if it had to be created and the node pool is full.
		 */
		int TTFindOrAdd(const State& s)
		{
			const uint64_t key = s.m_key;
			for (std::size_t i = key & m_ttMask;;)
			{
				TTSlot& slot = m_tt[i];
				int id = slot.id.load(std::memory_order_acquire);
				if (id == TT_EMPTY)
				{
					if (!slot.id.compare_exchange_strong(id, TT_BUSY, std::memory_order_acq_rel, std::memory_order_acquire))
						continue;   // someone else claimed it: read the same slot again

					const int created = AddNode(s);
					if (created < 0)
					{
						slot.id.store(TT_EMPTY, std::memory_order_release);
						return -1;
					}
					slot.key.store(key, std::memory_order_relaxed);
					slot.id.store(created, std::memory_order_release);   // publishes the node
					return created;
				}
				if (id == TT_BUSY)
				{
					std::this_thread::yield();   // the owner is building the node, it never waits on anything
					continue;
				}
				if (slot.key.load(std::memory_order_relaxed) == key)
					return id;
				i = (i + 1) & m_ttMask;
			}
		}

		/// Single-threaded insertion (Reroot).
		void TTInsert(uint64_t key, int id)
		{
			std::size_t i = key & m_ttMask;
			while (m_tt[i].id.load(std::memory_order_relaxed) >= 0 && m_tt[i].key.load(std::memory_order_relaxed) != key)
				i = (i + 1) & m_ttMask;
			m_tt[i].key.store(key, std::memory_order_relaxed);
			m_tt[i].id.store(id, std::memory_order_relaxed);
		}

		/// Takes a node from the pool and initialises it on @p s. Returns -1 if the pool is full.
		int AddNode(const State& s)
		{
			if (NodesFull())
				return -1;
			const int id = m_nodeCount.fetch_add(1, std::memory_order_relaxed);
			if (id >= static_cast<int>(m_maxNodes))
				return -1;

			Node* n = new (&m_nodes[id]) Node();
			n->s = s;
			n->wins.store(0, std::memory_order_relaxed);
			n->visits.store(0, std::memory_order_relaxed);
			n->virtualLoss.store(0, std::memory_order_relaxed);
			n->first.store(-1, std::memory_order_relaxed);
			n->expanded.store(0, std::memory_order_relaxed);
			n->count = 0;
			n->generating.store(false, std::memory_order_relaxed);

			int8_t status = 0;
			int16_t depth = 0;
			if (s.winner() != -1)
				status = 1;
			else
				SolveRace(s, status, depth);
			n->solveDepth.store(depth, std::memory_order_relaxed);
			n->proven.store(status, std::memory_order_relaxed);
			return id;
		}

		/**
		 * @brief Generates the moves of @p node and turns their scores into priors (softmax).
		 *
		 * The first thread to set `generating` builds the edges; the others do NOT wait: they evaluate the
		 * node as a leaf for this iteration. The edges are published by the release store on `first`.
		 *
		 * @return false if the edges are not available (being built by another thread, or edge pool full).
		 */
		bool EnsureEdges(int node)
		{
			Node& n = m_nodes[node];
			if (n.first.load(std::memory_order_acquire) >= 0)
				return true;
			if (n.generating.exchange(true, std::memory_order_acq_rel))
				return n.first.load(std::memory_order_acquire) >= 0;

			Move moves[MAX_MOVES];
			int score[MAX_MOVES];
			const int count = GenerateMoves(n.s, moves, score);

			// On failure `generating` stays true: the node remains a leaf until the next Reroot / Reset.
			if (m_edgeCount.load(std::memory_order_relaxed) + count > static_cast<int>(m_maxEdges))
				return false;
			const int first = m_edgeCount.fetch_add(count, std::memory_order_relaxed);
			if (first + count > static_cast<int>(m_maxEdges))
				return false;

			double maxScore = -1e9;
			for (int i = 0; i < count; ++i)
				maxScore = std::max(maxScore, static_cast<double>(score[i]));
			double weight[MAX_MOVES], sum = 0;
			for (int i = 0; i < count; ++i)
			{
				weight[i] = std::exp((std::clamp(static_cast<double>(score[i]), -5.0, 10.0) - std::clamp(maxScore, -5.0, 10.0)) / MCTS_PRIOR_T);
				sum += weight[i];
			}

			for (int i = 0; i < count; ++i)
			{
				Edge* e = new (&m_edges[first + i]) Edge();
				e->child = -1;
				e->p = static_cast<float>(weight[i] / sum);
				e->amafWins.store(0, std::memory_order_relaxed);
				e->amafVisits.store(0, std::memory_order_relaxed);
				e->move = moves[i];
			}

			n.count = static_cast<int16_t>(count);
			n.expanded.store(0, std::memory_order_relaxed);
			n.first.store(first, std::memory_order_release);   // publishes the edges
			return true;
		}

		static int Widen(int nodeVisits)
		{
			return 2 + static_cast<int>(MCTS_WIDEN * std::sqrt(static_cast<double>(nodeVisits)));
		}

		/**
		 * @brief Expands the next untried edge of @p node (the moves are sorted best first).
		 *
		 * The resulting position is first looked up in the transposition table: if it already exists, the
		 * edge points to that node instead of creating a duplicate.
		 *
		 * @param force Expand even if progressive widening would not allow it (every expanded child is lost).
		 * @return Index of the expanded edge, or -1 (lock busy, nothing to expand, widening, pool full).
		 */
		int ExpandEdge(int node, bool force)
		{
			std::unique_lock<std::mutex> lk(LockOf(node), std::try_to_lock);
			if (!lk.owns_lock())
				return -1;

			Node& n = m_nodes[node];
			const int first = n.first.load(std::memory_order_acquire);
			const int ex = n.expanded.load(std::memory_order_relaxed);   // authoritative: we hold the lock
			if (first < 0 || ex >= n.count)
				return -1;
			if (!force && ex >= Widen(n.visits.load(std::memory_order_relaxed)))
				return -1;

			const int e = first + ex;
			State next = n.s;
			next.apply(m_edges[e].move);

			const int child = MCTS_USE_TT ? TTFindOrAdd(next) : AddNode(next);
			if (child < 0)
				return -1;

			m_edges[e].child = child;
			n.expanded.store(static_cast<int16_t>(ex + 1), std::memory_order_release);   // publishes the child
			return e;
		}

		// ---------------------------------------------------------------- one iteration

		void RunIteration(Worker& w)
		{
			std::vector<int>& path = w.path;
			std::vector<int>& pathEdge = w.pathEdge;
			path.clear();
			pathEdge.clear();
			int node = 0;
			path.push_back(0);

			while (m_nodes[node].proven.load(std::memory_order_acquire) == 0)
			{
				Node& n = m_nodes[node];
				const int visits = n.visits.load(std::memory_order_relaxed);
				if (visits == 0 || !EnsureEdges(node))
					break;

				const int expanded = n.expanded.load(std::memory_order_acquire);
				const bool canExpand = expanded < n.count && !NodesFull();
				bool expandedNow = false;
				int e = -1;

				if (canExpand && expanded < Widen(visits))
				{
					e = ExpandEdge(node, false);
					expandedNow = e >= 0;
				}
				if (e < 0)
				{
					e = SelectEdge(node);
					if (e < 0 && canExpand)
					{
						e = ExpandEdge(node, true);
						expandedNow = e >= 0;
					}
				}
				if (e < 0)
					break;

				const int child = m_edges[e].child;
				if (std::find(path.begin(), path.end(), child) != path.end())
					break;   // the graph has a cycle here: evaluate the current node instead

				m_nodes[child].virtualLoss.fetch_add(1, std::memory_order_relaxed);
				path.push_back(child);
				pathEdge.push_back(e);
				node = child;
				if (expandedNow)
					break;
			}

			for (auto& p : w.played)
				p.fill(0);

			double reward;
			const Node& leaf = m_nodes[node];
			const int8_t status = leaf.proven.load(std::memory_order_acquire);
			if (status != 0)
				reward = status > 0 ? 1.0 : 0.0;
			else
			{
				int8_t dist[2][81];
				leaf.s.distMap(goalRow(0), dist[0]);
				leaf.s.distMap(goalRow(1), dist[1]);
				const double evaluate = EvaluateFrom(leaf.s, dist);
				const double rollout = Rollout(leaf.s, dist, w);
				reward = MCTS_MIX * rollout + (1.0 - MCTS_MIX) * evaluate;
			}

			Backpropagation(w, reward);
		}

		/**
		 * @brief PUCT + RAVE selection among the expanded children of @p node.
		 *
		 * score = Q + c * prior * sqrt(N) / (1 + n), with virtual loss counted as visits without win.
		 * A child proven won is returned at once; a child proven lost is skipped.
		 * @return Index of the chosen edge, or -1 if every expanded child is proven lost.
		 */
		int SelectEdge(int node) const
		{
			const Node& n = m_nodes[node];
			const int first = n.first.load(std::memory_order_acquire);
			const int expanded = n.expanded.load(std::memory_order_acquire);
			const int parentN = n.visits.load(std::memory_order_relaxed) + n.virtualLoss.load(std::memory_order_relaxed);
			const double sqrtN = std::sqrt(static_cast<double>(std::max(1, parentN)));
			int best = -1;
			double bestScore = -1e18;

			for (int i = 0; i < expanded; ++i)
			{
				const int e = first + i;
				const Edge& edge = m_edges[e];
				const Node& c = m_nodes[edge.child];

				const int8_t status = c.proven.load(std::memory_order_acquire);
				if (status > 0)
					return e;          // a winning move: no need to look further
				if (status < 0)
					continue;          // a losing move

				const int cv = c.visits.load(std::memory_order_relaxed) + c.virtualLoss.load(std::memory_order_relaxed);
				const double wins = static_cast<double>(c.wins.load(std::memory_order_relaxed)) / SCALE;
				double q = cv > 0 ? wins / cv : 0.5;
				if (MCTS_USE_RAVE)
				{
					const int av = edge.amafVisits.load(std::memory_order_relaxed);
					if (av > 0)
					{
						const double aw = static_cast<double>(edge.amafWins.load(std::memory_order_relaxed)) / SCALE;
						const double beta = std::sqrt(MCTS_RAVE_K / (3.0 * cv + MCTS_RAVE_K));
						q = (1.0 - beta) * q + beta * (aw / av);
					}
				}
				const double score = q + m_c * edge.p * sqrtN / (1.0 + cv);
				if (score > bestScore)
				{
					bestScore = score;
					best = e;
				}
			}
			return best;
		}

		/**
		 * @brief Sends the result of the iteration back up the worker's path, from the leaf to the root.
		 *
		 * At each node: visits + 1, wins + reward, virtual loss - 1, then the point of view flips.
		 * RAVE: each move of the node that its player played LATER in the iteration is credited with the result.
		 * A proven child is passed to Solve() for its parent (the previous node of the path).
		 */
		void Backpropagation(Worker& w, double reward)
		{
			const std::vector<int>& path = w.path;
			int64_t r = static_cast<int64_t>(std::llround(reward * static_cast<double>(SCALE)));

			for (int k = static_cast<int>(path.size()) - 1; k >= 0; --k)
			{
				Node& n = m_nodes[path[k]];
				n.visits.fetch_add(1, std::memory_order_relaxed);
				n.wins.fetch_add(r, std::memory_order_relaxed);
				if (k > 0)
					n.virtualLoss.fetch_sub(1, std::memory_order_relaxed);

				if (MCTS_USE_RAVE)
				{
					const int first = n.first.load(std::memory_order_acquire);
					if (first >= 0)
					{
						const MoveSet& mine = w.played[n.s.m_turn];
						const int64_t value = SCALE - r;
						const int expanded = n.expanded.load(std::memory_order_acquire);
						for (int i = 0; i < expanded; ++i)
						{
							Edge& e = m_edges[first + i];
							if (HasMove(mine, e.move))
							{
								e.amafVisits.fetch_add(1, std::memory_order_relaxed);
								e.amafWins.fetch_add(value, std::memory_order_relaxed);
							}
						}
					}
				}

				if (k > 0)
				{
					const int parent = path[k - 1];
					AddMove(w.played[m_nodes[parent].s.m_turn], m_edges[w.pathEdge[k - 1]].move);
					if (n.proven.load(std::memory_order_acquire) != 0)
						Solve(parent, path[k]);
				}
				r = SCALE - r;
			}
		}

		/**
		 * @brief Propagates a proven result from @p child to @p parent (MCTS-Solver).
		 *
		 * Blocking lock on the parent's stripe: the critical section is tiny and the thread holds no other
		 * lock, so waiting here can never deadlock. The lock also freezes the parent's `expanded`.
		 *  - Child won by its mover: the parent is lost for the player who moved into it (shortest win kept).
		 *  - Every child lost: the parent is won, but only if ALL legal moves were generated, i.e. the player to
		 *    move has no wall left (the generator skips many walls).
		 */
		void Solve(int parent, int child)
		{
			std::lock_guard<std::mutex> lk(LockOf(parent));
			Node& p = m_nodes[parent];
			const Node& c = m_nodes[child];

			const int8_t ps = p.proven.load(std::memory_order_relaxed);
			if (c.proven.load(std::memory_order_acquire) > 0)
			{
				const int d = c.solveDepth.load(std::memory_order_relaxed) + 1;
				if (ps == 0 || (ps < 0 && d < p.solveDepth.load(std::memory_order_relaxed)))
				{
					p.solveDepth.store(static_cast<int16_t>(d), std::memory_order_relaxed);
					p.proven.store(-1, std::memory_order_release);
				}
				return;
			}

			if (ps != 0)
				return;
			const int first = p.first.load(std::memory_order_acquire);
			if (first < 0)
				return;
			const int expanded = p.expanded.load(std::memory_order_relaxed);
			if (expanded < p.count)
				return;
			if (p.s.m_wallsLeft[p.s.m_turn] > 0)
				return;

			int longest = 0;
			for (int i = 0; i < expanded; ++i)
			{
				const Node& other = m_nodes[m_edges[first + i].child];
				if (other.proven.load(std::memory_order_acquire) >= 0)
					return;
				longest = std::max<int>(longest, other.solveDepth.load(std::memory_order_relaxed));
			}
			p.solveDepth.store(static_cast<int16_t>(longest + 1), std::memory_order_relaxed);
			p.proven.store(1, std::memory_order_release);
		}

		/**
		 * @brief Solves a pure race (no wall left on either side) when the gap in distance is large.
		 * @param[out] status -1 if the side to move wins, 1 if it loses, unchanged (0) when the race is close.
		 * @param[out] depth  Number of plies until the end of the game.
		 */
		static void SolveRace(const State& s, int8_t& status, int16_t& depth)
		{
			if (s.m_wallsLeft[0] != 0 || s.m_wallsLeft[1] != 0)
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

		// ---------------------------------------------------------------- tree reuse (single-threaded)

		NodeData Load(int i) const
		{
			const Node& n = m_nodes[i];
			return NodeData{ n.s,
				n.wins.load(std::memory_order_relaxed),
				n.visits.load(std::memory_order_relaxed),
				n.first.load(std::memory_order_relaxed),
				n.expanded.load(std::memory_order_relaxed),
				n.count,
				n.solveDepth.load(std::memory_order_relaxed),
				n.proven.load(std::memory_order_relaxed) };
		}

		void Store(int i, const NodeData& d, int first)
		{
			Node& n = m_nodes[i];
			n.s = d.s;
			n.wins.store(d.wins, std::memory_order_relaxed);
			n.visits.store(d.visits, std::memory_order_relaxed);
			n.virtualLoss.store(0, std::memory_order_relaxed);
			n.first.store(first, std::memory_order_relaxed);
			n.expanded.store(first >= 0 ? d.expanded : 0, std::memory_order_relaxed);
			n.count = first >= 0 ? d.count : 0;
			n.solveDepth.store(d.solveDepth, std::memory_order_relaxed);
			n.proven.store(d.proven, std::memory_order_relaxed);
			n.generating.store(first >= 0, std::memory_order_relaxed);
		}

		/**
		 * @brief Makes @p newRoot the root (node 0) and drops every node no longer reachable from it.
		 *
		 * Compacted in place, no big allocation:
		 *  - the kept nodes (breadth-first walk, so cycles and shared nodes are handled) get new indices in
		 *    increasing order of their old index, so every node moves to an index <= its old one; the only
		 *    exception is the swap that puts the new root at 0, handled with two saved copies;
		 *  - the edge blocks of the kept nodes are moved down in increasing order of their old position;
		 *  - the transposition table is rebuilt.
		 */
		void Reroot(int newRoot)
		{
			const int n = static_cast<int>(Size());

			std::vector<char> reached(n, 0);
			std::vector<int> kept;
			kept.reserve(1024);
			reached[newRoot] = 1;
			kept.push_back(newRoot);
			for (std::size_t q = 0; q < kept.size(); ++q)
			{
				const Node& node = m_nodes[kept[q]];
				const int first = node.first.load(std::memory_order_relaxed);
				if (first < 0)
					continue;
				const int ex = node.expanded.load(std::memory_order_relaxed);
				for (int i = 0; i < ex; ++i)
				{
					const int c = m_edges[first + i].child;
					if (c >= 0 && c < n && !reached[c])
					{
						reached[c] = 1;
						kept.push_back(c);
					}
				}
			}

			std::sort(kept.begin(), kept.end());
			std::vector<int> remap(n, -1);
			for (int r = 0; r < static_cast<int>(kept.size()); ++r)
				remap[kept[r]] = r;
			const int lowest = kept[0];
			if (lowest != newRoot)
			{
				remap[lowest] = remap[newRoot];
				remap[newRoot] = 0;
			}

			// Edges: move each kept block down, in increasing order of its old position (new <= old).
			std::vector<int> owners;
			owners.reserve(kept.size());
			for (const int old : kept)
				if (m_nodes[old].first.load(std::memory_order_relaxed) >= 0)
					owners.push_back(old);
			std::sort(owners.begin(), owners.end(), [this](int a, int b)
				{
					return m_nodes[a].first.load(std::memory_order_relaxed) < m_nodes[b].first.load(std::memory_order_relaxed);
				});

			std::vector<int> newFirst(n, -1);
			int edgeTotal = 0;
			for (const int old : owners)
			{
				const Node& node = m_nodes[old];
				const int src = node.first.load(std::memory_order_relaxed);
				for (int i = 0; i < node.count; ++i)
				{
					Edge& from = m_edges[src + i];
					Edge& to = m_edges[edgeTotal + i];
					const int child = from.child >= 0 ? remap[from.child] : -1;
					if (&to != &from)
					{
						to.p = from.p;
						to.move = from.move;
						to.amafWins.store(from.amafWins.load(std::memory_order_relaxed), std::memory_order_relaxed);
						to.amafVisits.store(from.amafVisits.load(std::memory_order_relaxed), std::memory_order_relaxed);
					}
					to.child = child;
				}
				newFirst[old] = edgeTotal;
				edgeTotal += node.count;
			}

			// Nodes: everything moves to an index <= its old one, except the root / lowest swap.
			const NodeData rootData = Load(newRoot);
			const NodeData lowestData = Load(lowest);
			for (const int old : kept)
			{
				if (old == newRoot || old == lowest)
					continue;
				Store(remap[old], Load(old), newFirst[old]);
			}
			if (lowest != newRoot)
				Store(remap[lowest], lowestData, newFirst[lowest]);
			Store(0, rootData, newFirst[newRoot]);

			m_nodeCount.store(static_cast<int>(kept.size()), std::memory_order_relaxed);
			m_edgeCount.store(edgeTotal, std::memory_order_relaxed);

			ClearTT();
			if (MCTS_USE_TT)
				for (int i = 0; i < static_cast<int>(kept.size()); ++i)
					TTInsert(m_nodes[i].s.m_key, i);
		}

		// ---------------------------------------------------------------- move choice and time

		/**
		 * @brief Early stop test (worker 0 only): true when the most visited root move can no longer be overtaken.
		 * Never stops before 30 % of the budget, while root moves are untried, while the best move is proven,
		 * or while it repeats a position of the game.
		 */
		bool CannotChange() const
		{
			using namespace std::chrono;
			const Node& root = m_nodes[0];
			const int rootFirst = root.first.load(std::memory_order_acquire);
			if (rootFirst < 0)
				return false;
			const int ex = root.expanded.load(std::memory_order_acquire);

			int best = -1, first = 0, second = 0;
			for (int i = 0; i < ex; ++i)
			{
				const int child = m_edges[rootFirst + i].child;
				const int v = m_nodes[child].visits.load(std::memory_order_relaxed);
				if (v > first) { second = first; first = v; best = child; }
				else if (v > second) second = v;
			}
			if (best < 0 || ex < root.count || m_nodes[best].proven.load(std::memory_order_relaxed) != 0)
				return false;
			if (m_avoid && Repeats(best, *m_avoid))
				return false;

			const double iterations = static_cast<double>(Iterations() - m_startIterations);
			const auto now = clock_t_::now();
			const double elapsed = static_cast<double>(duration_cast<microseconds>(now - m_searchStart).count()) + 1.0;
			const double left = static_cast<double>(duration_cast<microseconds>(m_searchDeadline - now).count());
			const double remaining = iterations * left / elapsed;
			return elapsed >= 0.3 * (elapsed + left) && 0.9 * first - second > remaining;
		}

		/// Shortest-path length of the player who moved into @p child (tie-break between losing moves).
		int MoverDistance(int child) const
		{
			const State& s = m_nodes[child].s;
			const int mover = s.m_turn ^ 1;
			return s.shortest(s.m_position[mover], goalRow(mover));
		}

		/// Tells whether playing towards @p child goes back to an already seen position (also after the
		/// opponent's most visited reply, to catch two-move loops).
		bool Repeats(int child, const std::vector<uint64_t>& known) const
		{
			auto seen = [&known](uint64_t key)
				{
					return std::find(known.begin(), known.end(), key) != known.end();
				};

			const Node& n = m_nodes[child];
			if (seen(n.s.m_key))
				return true;
			const int first = n.first.load(std::memory_order_acquire);
			if (first < 0)
				return false;
			const int ex = n.expanded.load(std::memory_order_acquire);
			int reply = -1;
			for (int i = 0; i < ex; ++i)
			{
				const int r = m_edges[first + i].child;
				if (reply < 0 || m_nodes[r].visits.load(std::memory_order_relaxed) > m_nodes[reply].visits.load(std::memory_order_relaxed))
					reply = r;
			}
			return reply >= 0 && seen(m_nodes[reply].s.m_key);
		}

		/**
		 * @brief Chooses the move to play at the root, once the search is over (single-threaded).
		 *
		 * First among the moves that do not repeat a position, then among all of them:
		 *  1. a proven win, the shortest one;
		 *  2. an unproven move: among those with >= 90 % of the maximum visits, the best static evaluation;
		 *  3. everything is lost: the longest loss, then the move that keeps our own path shortest.
		 */
		Move BestMove(const std::vector<uint64_t>* avoid) const
		{
			const Node& root = m_nodes[0];
			const int rootFirst = root.first.load(std::memory_order_relaxed);
			if (rootFirst < 0 || root.count == 0)
				return NO_MOVE;
			const int ex = root.expanded.load(std::memory_order_relaxed);

			for (int pass = 0; pass < 2; ++pass)
			{
				auto allowed = [&](int child)
					{
						return pass == 1 || !avoid || m_nodes[child].proven.load(std::memory_order_relaxed) > 0 || !Repeats(child, *avoid);
					};

				// 1. Proven win: the shortest one
				int bestEdge = -1, bestKey = INT_MIN, maxVisits = 0;
				for (int i = 0; i < ex; ++i)
				{
					const Edge& e = m_edges[rootFirst + i];
					const Node& c = m_nodes[e.child];
					if (!allowed(e.child))
						continue;
					const int8_t status = c.proven.load(std::memory_order_relaxed);
					if (status > 0)
					{
						const int key = INT_MAX - c.solveDepth.load(std::memory_order_relaxed);
						if (key > bestKey) { bestKey = key; bestEdge = rootFirst + i; }
					}
					else if (status == 0)
						maxVisits = std::max(maxVisits, c.visits.load(std::memory_order_relaxed));
				}
				if (bestEdge >= 0)
					return m_edges[bestEdge].move;

				// 2. Unproven moves: among the most visited (>= 90 % of the max), the best static evaluation
				double bestEval = -1.0;
				for (int i = 0; i < ex; ++i)
				{
					const Edge& e = m_edges[rootFirst + i];
					const Node& c = m_nodes[e.child];
					if (!allowed(e.child) || c.proven.load(std::memory_order_relaxed) != 0
						|| c.visits.load(std::memory_order_relaxed) < 0.9 * maxVisits)
						continue;
					const double v = Evaluate(c.s);
					if (v > bestEval) { bestEval = v; bestEdge = rootFirst + i; }
				}
				if (bestEdge >= 0)
					return m_edges[bestEdge].move;

				// 3. Everything loses: the longest loss, then the move that keeps our path shortest
				for (int i = 0; i < ex; ++i)
				{
					const Edge& e = m_edges[rootFirst + i];
					const Node& c = m_nodes[e.child];
					if (!allowed(e.child) || c.proven.load(std::memory_order_relaxed) >= 0)
						continue;
					const int key = c.solveDepth.load(std::memory_order_relaxed) * 100 - MoverDistance(e.child);
					if (key > bestKey) { bestKey = key; bestEdge = rootFirst + i; }
				}
				if (bestEdge >= 0)
					return m_edges[bestEdge].move;
			}

			// Nothing expanded yet: the best move of the ordering
			return ex < root.count ? m_edges[rootFirst + ex].move : m_edges[rootFirst].move;
		}

		// ---------------------------------------------------------------- evaluation

		/**
		 * @brief Static evaluation of @p s, for the player who just moved (the one NOT to move).
		 * @param dist Distance maps indexed by PLAYER: dist[p] = distances to the goal row of player p.
		 */
		double EvaluateFrom(const State& s, const int8_t(*dist)[81]) const
		{
			const int me = s.m_turn, opp = me ^ 1;
			const double advantage = (dist[opp][s.m_position[opp]] - dist[me][s.m_position[me]]) + MCTS_TEMPO
				+ m_wallWeight * (s.m_wallsLeft[me] - s.m_wallsLeft[opp]);
			return 1.0 / (1.0 + std::exp(m_k * advantage));
		}

		double Evaluate(const State& s) const
		{
			int8_t dist[2][81];
			s.distMap(goalRow(0), dist[0]);
			s.distMap(goalRow(1), dist[1]);
			return EvaluateFrom(s, dist);
		}

		// ---------------------------------------------------------------- move generation

		/// Adds to @p h / @p v the (up to two) wall slots that block the step from (@p r, @p c) in direction @p dir.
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

		/// Walks every shortest path from @p start. @p h / @p v receive the slots that cut at least one step;
		/// @p nearH / @p nearV (optional) every slot around the cells reached in at most MCTS_DEF_STEPS steps.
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

		/// Gain of a wall for the player to move (two BFS). INT_MIN if illegal or if it closes a path.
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

		/// Generates the moves searched for @p s, sorted from the most to the least promising.
		static int GenerateMoves(const State& s, Move* out, int* score)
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

			if (s.m_wallsLeft[me] > 0)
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
						const int slot = std::countr_zero(bits);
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

		/// Rollout policy for walls: tries to block the opponent's next step on his shortest path.
		static bool RolloutWall(State& sim, int8_t(*dist)[81], Move& placed)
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
						const Move wall = orient ? vMove(std::countr_zero(bits)) : hMove(std::countr_zero(bits));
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
		 * @brief Plays a short random game from @p nodeState with the worker's RNG; records the moves for RAVE.
		 * @return For the player who moved into @p nodeState: 0.5 +- 0.5 * 0.98^plies if the game ended,
		 *         otherwise the static evaluation of the position reached.
		 */
		double Rollout(const State& nodeState, const int8_t(*startDist)[81], Worker& w) const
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
				if (sim.m_wallsLeft[me] > 0 && NextRand(w.rng, 100) < WALL_PERCENT && RolloutWall(sim, dist, wall))
				{
					AddMove(w.played[me], wall);
					continue;
				}

				const int count = sim.pawnMoves(pawn);
				Move chosen = pawn[0];
				// No wall left on either side: the race is deterministic, a random step only adds noise
				const bool race = sim.m_wallsLeft[0] == 0 && sim.m_wallsLeft[1] == 0;
				if (race || NextRand(w.rng, 100) < GREEDY_PERCENT)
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
						else if (d == bestDist && NextRand(w.rng, ++ties) == 0)
							chosen = pawn[i];
					}
				}
				else
				{
					chosen = pawn[NextRand(w.rng, static_cast<uint32_t>(count))];
				}
				AddMove(w.played[me], chosen);
				sim.apply(chosen);
			}

			const int winner = sim.winner();
			if (winner != -1)
			{
				const double margin = 0.5 * std::pow(0.98, plies);
				return (winner == justMovedPlayer) ? 0.5 + margin : 0.5 - margin;
			}

			// Cut short: the static evaluation of the position reached
			const double v = EvaluateFrom(sim, dist);   // for the player who moved last in the simulation
			return ((sim.m_turn ^ 1) == justMovedPlayer) ? v : 1.0 - v;
		}
	};
}