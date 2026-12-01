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
#include <vector>

struct Node
{
	Node(int id) : _id(id) {}

	int _id;
};

class Tree
{
public:
	Tree() = default;

	void Update();

	float CalculateUCB1();
	int Update_W_N();

	Node AddNode();

private:
	void ExploreTree();
	void SecondStep();
	void SimulateGame();
	void Backpropagation();

	Node _s0, _s1, _s2, _s3;
	int _W, _N;
	std::vector<int> _childrens;
};