// mcts.h - Multithreaded MCTS (shared tree, "tree parallelism") for Quoridor.
//
// Standard C++ synchronization primitives used:
//   std::thread             : persistent worker pool (created once, reused for every move)
//   std::condition_variable : m_cvStart wakes the workers; m_cvDone wakes the main thread
//   //   std::mutex         : 256 striped mutexes (node id & 255).
//                             - ExpandChild (add a child): try_lock only, never waits
//                             - Solve (proof propagation): blocking lock, but no thread ever holds
//                               two locks at once -> no deadlock possible
//   std::atomic<bool>       : per-node `generating` flag, so only one thread builds a node's move list
//
// Design:
//   * Nodes and move lists live in two preallocated pools (no reallocation => pointers/indices stay valid
//     while several threads read the tree). A node id is obtained with an atomic fetch_add.
//   * A node is published to other threads by a release store on its parent's childrenCount;
//     readers use an acquire load, so they always see a fully initialised child.
//   * Virtual loss: when a thread descends into a child it adds 1 "visit without win" on it, which
//     steers the other threads towards different branches. It is removed during backpropagation.
//   * Each worker has its own RNG (no sharing, no lock) and its own iteration counter (64-byte aligned).
//   * Search results are read only after every worker has finished: BestMove / Reroot are single-threaded.

#pragma once
#include "../Rules/quoridor.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <thread>
#include <utility>
#include <vector>
#include <bit>

#ifndef MCTS_C
#define MCTS_C 1.414            // UCB1 exploration constant
#endif
#ifndef MCTS_ROLLOUT
#define MCTS_ROLLOUT 1          // leaf value: 1 = heuristic rollout, 0 = static evaluation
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
		// workerCount : number of search threads (clamped to [1, hardware_concurrency]).
		// maxNodes    : size of the node pool, shared by ALL threads (64 bytes per node).
		explicit MCTS(const State& rootState, int workerCount = 1, std::size_t maxNodes = 500000)
			: m_maxNodes(maxNodes), m_maxLists(std::max<std::size_t>(1, maxNodes / 4)),
			m_nodes(maxNodes), m_lists(std::max<std::size_t>(1, maxNodes / 4))
		{
			std::random_device rd;
			uint64_t seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^ rootState.m_key;
			if (seed == 0)
				seed = 0x9E3779B97F4A7C15ull;

			uint64_t rng = seed;
			m_c = Vary(MCTS_C, rng);
			m_k = Vary(MCTS_K, rng);
			m_wallWeight = Vary(MCTS_WALL_WEIGHT, rng);

			const int available = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

			workerCount = std::clamp(workerCount, 1, available);

			m_workers.resize(workerCount);
			for (auto& w : m_workers)
			{
				w.rng = splitmix64(seed) | 1ull;
				w.iterations = 0;
			}

			Reset(rootState);

			// The calling thread is worker 0; the pool holds the other workerCount - 1 threads.
			for (int i = 1; i < workerCount; ++i)
				m_threads.emplace_back([this, i] { PoolLoop(i); });
		}

		~MCTS()
		{
			// Tell the worker threads to quit and wait for them to finish.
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

		int Workers() const
		{
			return static_cast<int>(m_workers.size());
		}

		uint64_t Iterations() const
		{
			uint64_t total = 0;
			for (const auto& w : m_workers)
				total += w.iterations;
			return total;
		}

		std::size_t NodeCount() const
		{
			return Size();
		}

		// Single-threaded: call it between two searches.
		void Advance(Move m)
		{
			State next = m_nodes[0].state;
			next.apply(m);

			int child = -1;
			const int li = m_nodes[0].list.load(std::memory_order_relaxed);
			if (li >= 0)
			{
				const Lists& L = m_lists[li];
				const int cnt = L.childrenCount.load(std::memory_order_relaxed);
				for (int i = 0; i < cnt; ++i)
					if (m_nodes[L.children[i]].move == m)
						child = L.children[i];
			}

			if (child < 0 || m_nodes[child].state.m_key != next.m_key)
				Reset(next);
			else
				Reroot(child);
		}

		void RootStats(std::vector<std::pair<Move, int>>& out) const
		{
			const int li = m_nodes[0].list.load(std::memory_order_relaxed);
			if (li < 0)
				return;
			const Lists& root = m_lists[li];
			const int cnt = root.childrenCount.load(std::memory_order_relaxed);
			for (int i = 0; i < cnt; ++i)
				out.emplace_back(m_nodes[root.children[i]].move, m_nodes[root.children[i]].visits.load(std::memory_order_relaxed));
		}

		// Runs every worker on the SAME tree until the deadline, then returns the best move.
		Move SearchForTime(int budgetMs, int marginMs = -1, const std::vector<uint64_t>* avoid = nullptr)
		{
			using clock = std::chrono::steady_clock;

			const int margin = (marginMs >= 0) ? marginMs : std::max(20, budgetMs / 20);
			const auto deadline = clock::now() + std::chrono::milliseconds(std::max(1, budgetMs - margin));

			EnsureLists(0);

			const int n = static_cast<int>(m_workers.size());
			if (n == 1)
			{
				WorkerLoop(m_workers[0], deadline);
				return BestMove(avoid);
			}

			{
				std::lock_guard<std::mutex> lk(m_poolMutex);
				m_deadline = deadline;
				m_running = n - 1;
				++m_generation;
			}
			m_cvStart.notify_all();

			WorkerLoop(m_workers[0], deadline);

			{
				std::unique_lock<std::mutex> lk(m_poolMutex);
				m_cvDone.wait(lk, [this] { return m_running == 0; });
			}
			return BestMove(avoid);
		}

	private:
		using clock_t_ = std::chrono::steady_clock;

		struct Lists
		{
			std::array<int, MAX_MOVES> children;
			std::array<Move, MAX_MOVES> untried;
			std::array<int8_t, MAX_MOVES> prior;
			std::atomic<int> childrenCount;   // written under the node's lock, read lock-free (acquire)
			int untriedCount;                 // only touched under the node's lock (or single-threaded)
			int total;						  // number of generated moves; immutable once the list is published
			bool complete;                    // true if the list holds ALL legal moves (no wall was pruned): required for loss proofs
			int owner;                        // node that owns this list (needed by Reroot)
		};

		// 64 bytes = one cache line: no false sharing between two neighbouring nodes.
		struct alignas(64) Node
		{
			State state;
			std::atomic<int64_t> wins;        // fixed point, SCALE = 1.0, from the point of view of the player who moved INTO the node
			std::atomic<int> visits;
			std::atomic<int> virtualLoss;
			std::atomic<int> list;            // index in _lists, -1 while not expanded
			int parent;
			std::atomic<int16_t> solveDepth;
			std::atomic<int8_t> proven;       // +1: player who moved into the node wins, -1: loses, 0: unknown
			Move move;
			int8_t prior;
			std::atomic<bool> generating;     // true once a thread started building this node's move list
		};

		struct alignas(64) Worker
		{
			uint64_t rng = 1;
			uint64_t iterations = 0;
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
			{}

			~Pool()
			{ 
				::operator delete(m_p, std::align_val_t{ alignof(T) });
			}

			Pool(const Pool&) = delete;

			Pool& operator=(const Pool&) = delete;
			T& operator[](std::size_t i) { return m_p[i]; }
			const T& operator[](std::size_t i) const { return m_p[i]; }
		private:
			T* m_p;
		};

		static constexpr int MAX_PLIES = 200;
		static constexpr int GREEDY_PERCENT = 80;
		static constexpr int WALL_PERCENT = 20;
		static constexpr int MIN_WALL_SCORE = 1;
		static constexpr int LOCKS = 256;
		static constexpr int64_t SCALE = 1 << 16;

		const std::size_t m_maxNodes;
		const std::size_t m_maxLists;

		Pool<Node> m_nodes;
		Pool<Lists> m_lists;
		std::atomic<int> m_nodeCount{ 0 };    // may overshoot _maxNodes: always read through Size()
		std::atomic<int> m_listCount{ 0 };    // idem, ListSize()
		std::array<PaddedMutex, LOCKS> m_locks;

		// constant after construction => read without synchronisation
		double m_c;
		double m_k;
		double m_wallWeight;

		// thread pool
		std::vector<Worker> m_workers;
		std::vector<std::thread> m_threads;
		std::mutex m_poolMutex;
		std::condition_variable m_cvStart, m_cvDone;
		uint64_t m_generation = 0;
		int m_running = 0;
		bool m_quit = false;
		clock_t_::time_point m_deadline;

		std::size_t Size() const
		{
			return std::min<std::size_t>(static_cast<std::size_t>(m_nodeCount.load(std::memory_order_relaxed)), m_maxNodes);
		}

		std::size_t ListSize() const
		{
			return std::min<std::size_t>(static_cast<std::size_t>(m_listCount.load(std::memory_order_relaxed)), m_maxLists);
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

				WorkerLoop(m_workers[index], deadline);

				{
					std::lock_guard<std::mutex> lk(m_poolMutex);
					if (--m_running == 0)
						m_cvDone.notify_one();
				}
			}
		}

		void WorkerLoop(Worker& w, clock_t_::time_point deadline)
		{
			do
			{
				RunIteration(w);
				++w.iterations;
			} while (m_nodes[0].proven.load(std::memory_order_relaxed) == 0 && clock_t_::now() < deadline);
		}

		void Reset(const State& s)
		{
			m_nodeCount.store(0, std::memory_order_relaxed);
			m_listCount.store(0, std::memory_order_relaxed);
			const int id = m_nodeCount.fetch_add(1, std::memory_order_relaxed);
			InitNode(id, s, -1, NO_MOVE, 0, 0);
		}

		void InitNode(int id, const State& s, int parent, Move a, int8_t prior, int virtualLoss)
		{
			Node* n = new (&m_nodes[id]) Node();
			n->state = s;
			n->parent = parent;
			n->move = a;
			n->prior = prior;
			n->wins.store(0, std::memory_order_relaxed);
			n->visits.store(0, std::memory_order_relaxed);
			n->virtualLoss.store(virtualLoss, std::memory_order_relaxed);
			n->list.store(-1, std::memory_order_relaxed);
			n->solveDepth.store(0, std::memory_order_relaxed);
			// Only an actual win (game rules) is a proof. Distance estimates are heuristics, not proofs.
			n->proven.store(s.winner() != -1 ? 1 : 0, std::memory_order_relaxed);
			n->generating.store(false, std::memory_order_relaxed);
		}

		/**
		* Generates the move list of a node. The first thread to set `generating` computes it; the others do
		* NOT wait: they simply evaluate the node as a leaf for this iteration. No mutex is needed here
		* because only the thread that won the exchange writes n.list (release store = publication).
		 */
		bool EnsureLists(int node)
		{
			Node& n = m_nodes[node];
			if (n.list.load(std::memory_order_acquire) >= 0)
				return true;

			if (n.generating.exchange(true, std::memory_order_acq_rel))
				return n.list.load(std::memory_order_acquire) >= 0;

			Move tmpMoves[MAX_MOVES];
			int8_t tmpPrior[MAX_MOVES];
			const int count = GenerateMoves(n.state, tmpMoves, tmpPrior);

			if (m_listCount.load(std::memory_order_relaxed) >= static_cast<int>(m_maxLists))
			{
				n.generating.store(false, std::memory_order_release);
				return false;
			}
			const int id = m_listCount.fetch_add(1, std::memory_order_relaxed);
			if (id >= static_cast<int>(m_maxLists))
			{
				n.generating.store(false, std::memory_order_release);
				return false;
			}

			Lists* L = new (&m_lists[id]) Lists();
			L->owner = node;
			L->childrenCount.store(0, std::memory_order_relaxed);
			L->untriedCount = count;
			L->total = count;
			L->complete = (n.state.m_wallsLeft[n.state.m_turn] == 0);
			std::copy(tmpMoves, tmpMoves + count, L->untried.begin());
			std::copy(tmpPrior, tmpPrior + count, L->prior.begin());
			n.list.store(id, std::memory_order_release);
			return true;
		}

		static int Widen(int nodeVisits, int totalMoves)
		{
			if (totalMoves <= 6) return totalMoves;
			return 2 + static_cast<int>(MCTS_WIDEN * std::sqrt(static_cast<double>(nodeVisits)));
		}

		// Adds one child (best untried move first). Returns the new node id, or -1 (lock busy, nothing to add, pool full).
		int ExpandChild(int node, Lists& L)
		{
			std::unique_lock<std::mutex> lk(LockOf(node), std::try_to_lock);
			if (!lk.owns_lock())
				return -1;

			Node& n = m_nodes[node];
			const int cnt = L.childrenCount.load(std::memory_order_relaxed);   // authoritative: we hold the lock
			if (L.untriedCount == 0 || cnt >= Widen(n.visits.load(std::memory_order_relaxed), L.total) || cnt >= static_cast<int>(MAX_MOVES))
				return -1;

			if (m_nodeCount.load(std::memory_order_relaxed) >= static_cast<int>(m_maxNodes))
				return -1;
			const int id = m_nodeCount.fetch_add(1, std::memory_order_relaxed);
			if (id >= static_cast<int>(m_maxNodes))
				return -1;

			const int slot = --L.untriedCount;
			const Move a = L.untried[slot];
			State next = n.state;
			next.apply(a);

			// virtualLoss starts at 1: the creating thread is "inside" the node until its backpropagation,
			// so another thread never sees a child with 0 visits and 0 virtual loss.
			InitNode(id, next, node, a, L.prior[slot], 1);
			L.children[cnt] = id;
			L.childrenCount.store(cnt + 1, std::memory_order_release);   // publishes the child
			return id;
		}

		void RunIteration(Worker& w)
		{
			int node = 0;

			while (m_nodes[node].proven.load(std::memory_order_acquire) == 0)
			{
				Node& n = m_nodes[node];
				const int visitsHere = n.visits.load(std::memory_order_relaxed);
				if (visitsHere == 0 || !EnsureLists(node))
					break;

				Lists& L = m_lists[n.list.load(std::memory_order_acquire)];
				int cnt = L.childrenCount.load(std::memory_order_acquire);

				if (cnt < Widen(visitsHere, L.total))
				{
					const int created = ExpandChild(node, L);
					if (created >= 0)
					{
						node = created;   // already carries its virtual loss
						break;
					}
					cnt = L.childrenCount.load(std::memory_order_acquire);
				}

				const int next = SelectNode(node, L, cnt);
				if (next < 0)
					break;
				m_nodes[next].virtualLoss.fetch_add(1, std::memory_order_relaxed);
				node = next;
			}

			const int8_t status = m_nodes[node].proven.load(std::memory_order_acquire);
			double reward;
			if (status > 0)
				reward = 1.0;
			else if (status < 0)
				reward = 0.0;
			else if (MCTS_ROLLOUT)
				reward = Rollout(m_nodes[node].state, w.rng);
			else
				reward = Evaluate(m_nodes[node].state);

			Backpropagation(node, reward);
		}

		double Evaluate(const State& s) const
		{
			const int me = s.m_turn, opp = me ^ 1;
			int8_t dMe[81], dOpp[81];
			s.distMap(goalRow(me), dMe);
			s.distMap(goalRow(opp), dOpp);
			const double advantage = (dOpp[s.m_position[opp]] - dMe[s.m_position[me]]) + MCTS_TEMPO
				+ m_wallWeight * (s.m_wallsLeft[me] - s.m_wallsLeft[opp]);
			return 1.0 / (1.0 + std::exp(m_k * advantage));
		}

		int SelectNode(int node, const Lists& L, int childrenCount) const
		{
			const Node& parent = m_nodes[node];
			int bestChild = -1;
			double bestScore = -1e9;
			const int parentN = parent.visits.load(std::memory_order_relaxed) + parent.virtualLoss.load(std::memory_order_relaxed);
			const double log_n = std::log(static_cast<double>(std::max(1, parentN)));

			for (int i = 0; i < childrenCount; i++)
			{
				const int child = L.children[i];
				const Node& c = m_nodes[child];

				if (c.proven.load(std::memory_order_acquire) < 0) continue;

				// Virtual loss = visits that brought no win.
				const int n = std::max(1, c.visits.load(std::memory_order_relaxed) + c.virtualLoss.load(std::memory_order_relaxed));
				const double w = static_cast<double>(c.wins.load(std::memory_order_relaxed)) / static_cast<double>(SCALE);
				const double prior = std::clamp((c.prior + 2) / 8.0, 0.0, 1.0);
				const double score = w / n + m_c * std::sqrt(log_n / n) + MCTS_BIAS * prior / (n + 1);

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
			int64_t r = static_cast<int64_t>(std::llround(reward * static_cast<double>(SCALE)));

			while (node != -1)
			{
				Node& n = m_nodes[node];
				n.visits.fetch_add(1, std::memory_order_relaxed);
				n.wins.fetch_add(r, std::memory_order_relaxed);
				if (n.parent != -1)
					n.virtualLoss.fetch_sub(1, std::memory_order_relaxed);
				r = SCALE - r;

				if (n.parent != -1 && n.proven.load(std::memory_order_acquire) != 0)
					Solve(n.parent, node);

				node = n.parent;
			}
		}

		// Proof propagation. Blocking lock on the parent's stripe: the critical section is tiny and the
		// thread holds no other lock, so waiting here can never deadlock.
		void Solve(int parent, int child)
		{
			std::lock_guard<std::mutex> lk(LockOf(parent));
			Node& P = m_nodes[parent];
			const Node& C = m_nodes[child];

			if (C.proven.load(std::memory_order_acquire) > 0)
			{
				const int d = C.solveDepth.load(std::memory_order_relaxed) + 1;
				if (P.proven.load(std::memory_order_relaxed) == 0 || d < P.solveDepth.load(std::memory_order_relaxed))
				{
					P.solveDepth.store(static_cast<int16_t>(d), std::memory_order_relaxed);
					P.proven.store(-1, std::memory_order_release);
				}
				return;
			}

			const int li = P.list.load(std::memory_order_acquire);
			if (li < 0 || P.proven.load(std::memory_order_relaxed) < 0)
				return;
			const Lists& L = m_lists[li];
			if (!L.complete || L.untriedCount > 0)
				return;

			const int cnt = L.childrenCount.load(std::memory_order_relaxed);
			int longest = 0;
			for (int i = 0; i < cnt; ++i)
			{
				const Node& ch = m_nodes[L.children[i]];
				if (ch.proven.load(std::memory_order_acquire) >= 0)
					return;
				longest = std::max<int>(longest, ch.solveDepth.load(std::memory_order_relaxed));
			}
			P.solveDepth.store(static_cast<int16_t>(longest + 1), std::memory_order_relaxed);
			P.proven.store(1, std::memory_order_release);
		}

		//result (single-threaded)
		bool Repeats(int child, const std::vector<uint64_t>& known) const
		{
			auto seen = [&known](uint64_t key)
				{
					return std::find(known.begin(), known.end(), key) != known.end();
				};

			if (seen(m_nodes[child].state.m_key))
				return true;
			const int li = m_nodes[child].list.load(std::memory_order_relaxed);
			if (li < 0)
				return false;

			const Lists& L = m_lists[li];
			const int cnt = L.childrenCount.load(std::memory_order_relaxed);
			int reply = -1;

			for (int i = 0; i < cnt; ++i)
				if (reply < 0 || m_nodes[L.children[i]].visits.load(std::memory_order_relaxed) > m_nodes[reply].visits.load(std::memory_order_relaxed))
					reply = L.children[i];

			return reply >= 0 && seen(m_nodes[reply].state.m_key);
		}

		Move BestMove(const std::vector<uint64_t>* avoid) const
		{
			const int li = m_nodes[0].list.load(std::memory_order_relaxed);
			if (li < 0)
				return NO_MOVE;
			const Lists& L = m_lists[li];
			const int cnt = L.childrenCount.load(std::memory_order_relaxed);

			int bestChild = -1;
			int bestKey = INT_MIN;

			for (int pass = 0; pass < 2 && bestChild < 0; ++pass)
			{
				for (int i = 0; i < cnt; ++i)
				{
					const int child = L.children[i];
					const Node& c = m_nodes[child];
					const int8_t status = c.proven.load(std::memory_order_relaxed);
					if (pass == 0 && avoid && status <= 0 && Repeats(child, *avoid))
						continue;

					const int depth = c.solveDepth.load(std::memory_order_relaxed);
					int key;
					if (status > 0)
						key = INT_MAX - depth;
					else if (status < 0)
						key = depth - (1 << 30);
					else
						key = c.visits.load(std::memory_order_relaxed);

					if (key > bestKey)
					{
						bestKey = key;
						bestChild = child;
					}
				}
			}

			if (bestChild == -1)
				return (L.untriedCount > 0) ? L.untried[L.untriedCount - 1] : NO_MOVE;

			return m_nodes[bestChild].move;
		}

		// Keeps only the subtree of newRoot, compacted in place (single-threaded, between two searches).
		// Children always have a larger id than their parent, so a kept node is moved to an index <= its old one.
		void Reroot(int newRoot)
		{
			const int n = static_cast<int>(Size());
			std::vector<int> remap(n, -1);
			int kept = 0;

			for (int i = newRoot; i < n; ++i)
				if (i == newRoot || remap[m_nodes[i].parent] >= 0)
					remap[i] = kept++;

			for (int i = newRoot; i < n; ++i)
			{
				const int j = remap[i];
				if (j < 0)
					continue;

				Node& src = m_nodes[i];
				Node& dst = m_nodes[j];
				const int parent = (i == newRoot) ? -1 : remap[src.parent];
				const State state = src.state;
				const Move move = src.move;
				const int8_t prior = src.prior;
				const int visits = src.visits.load(std::memory_order_relaxed);
				const int64_t wins = src.wins.load(std::memory_order_relaxed);
				const int list = src.list.load(std::memory_order_relaxed);
				const int16_t depth = src.solveDepth.load(std::memory_order_relaxed);
				const int8_t status = src.proven.load(std::memory_order_relaxed);

				dst.state = state;
				dst.parent = parent;
				dst.move = move;
				dst.prior = prior;
				dst.visits.store(visits, std::memory_order_relaxed);
				dst.wins.store(wins, std::memory_order_relaxed);
				dst.virtualLoss.store(0, std::memory_order_relaxed);
				dst.list.store(list, std::memory_order_relaxed);   // old list id, fixed below
				dst.solveDepth.store(depth, std::memory_order_relaxed);
				dst.proven.store(status, std::memory_order_relaxed);
				dst.generating.store(false, std::memory_order_relaxed);
			}

			// Lists: keep those whose owner survives, in their original order (new index <= old index).
			const int ln = static_cast<int>(ListSize());
			std::vector<int> listRemap(ln, -1);
			int keptLists = 0;
			for (int l = 0; l < ln; ++l)
			{
				const int owner = m_lists[l].owner;
				if (owner < 0 || owner >= n || remap[owner] < 0)
					continue;

				listRemap[l] = keptLists;
				Lists& dst = m_lists[keptLists];
				const Lists& src = m_lists[l];
				const int cnt = src.childrenCount.load(std::memory_order_relaxed);
				if (&dst != &src)
				{
					dst.children = src.children;
					dst.untried = src.untried;
					dst.prior = src.prior;
					dst.untriedCount = src.untriedCount;
					dst.childrenCount.store(cnt, std::memory_order_relaxed);
					dst.total = src.total;
					dst.complete = src.complete;
				}
				dst.owner = remap[owner];
				for (int k = 0; k < cnt; ++k)
					dst.children[k] = remap[dst.children[k]];
				++keptLists;
			}

			for (int j = 0; j < kept; ++j)
			{
				const int l = m_nodes[j].list.load(std::memory_order_relaxed);
				if (l >= 0)
					m_nodes[j].list.store(listRemap[l], std::memory_order_relaxed);
			}

			m_nodeCount.store(kept, std::memory_order_relaxed);
			m_listCount.store(keptLists, std::memory_order_relaxed);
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
			case DirN:
				add(h, r - 1, c);
				add(h, r - 1, c - 1);
				break;
			case DirS:
				add(h, r, c);
				add(h, r, c - 1);
				break;
			case DirW :
				add(v, r, c - 1);
				add(v, r - 1, c - 1);
				break;
			default:
				add(v, r, c);
				add(v, r - 1, c);
				break;
			}
		}

		// Find the wall slots that are on the shortest path from the player to its goal.
		static void PathWallMasks(const State& s, int player, const int8_t* dist, uint64_t& h, uint64_t& v)
		{
			const int start = s.m_position[player];
			if (dist[start] <= 0 || dist[start] >= 100)
				return;

			uint8_t stack[81];
			bool seen[81] = {};
			int top = 0;
			stack[top++] = static_cast<uint8_t>(start);
			seen[start] = true;

			while (top > 0)
			{
				const int cell = stack[--top];
				for (int d = 0; d < 4; ++d)
				{
					if (!s.canStep(cell, d))
						continue;
					const int next = cell + DELTA[d];
					if (dist[next] != dist[cell] - 1)
						continue;

					EdgeSlots(h, v, cell / 9, cell % 9, d);

					if (!seen[next])
					{
						seen[next] = true;
						stack[top++] = static_cast<uint8_t>(next);
					}
				}
			}
		}

		static int MasksToMoves(uint64_t h, uint64_t v, Move* out)
		{
			int n = 0;
			for (; h; h &= h - 1)
				out[n++] = hMove(std::countr_zero(h));
			for (; v; v &= v - 1)
				out[n++] = vMove(std::countr_zero(v));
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

		static int GenerateMoves(const State& s, Move* out, int8_t* prior)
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
				uint64_t h = 0, v = 0;
				PathWallMasks(s, opp, distOpp, h, v);

				Move walls[2 * 64];
				const int count = MasksToMoves(h, v, walls);
				for (int i = 0; i < count; ++i)
				{
					const int score = WallScore(s, walls[i], dMe, dOpp);
					if (score != INT_MIN)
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

		static bool RolloutWall(State& sim, int8_t(*dist)[81])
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

		static double Rollout(const State& nodeState, uint64_t& rng)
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

				if (sim.m_wallsLeft[me] > 0 && NextRand(rng, 100) < WALL_PERCENT && RolloutWall(sim, dist))
					continue;

				const int count = sim.pawnMoves(pawn);
				Move chosen = pawn[0];
				if (NextRand(rng, 100) < GREEDY_PERCENT)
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
						else if (d == bestDist && NextRand(rng, ++ties) == 0)
							chosen = pawn[i];
					}
				}
				else
				{
					chosen = pawn[NextRand(rng, static_cast<uint32_t>(count))];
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
	};
}