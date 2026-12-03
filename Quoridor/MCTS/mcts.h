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
#include <cmath>
#include <array>

template<typename State, typename Action, std::size_t MAX_ACTIONS>
class MCTS
{
public:
	MCTS(State rootState)
	{
		AddNode(rootState, -1, Action{});
	}

	void RunIteration()
	{
		int node = 0;

		while (untriedCount[node] == 0 && childrenCount[node] > 0)
			node = SelectNode(node);

		if (untriedCount[node] > 0)
		{
			int slot = --untriedCount[node];
			Action a = untried[node][slot];
			node = AddNode(states[node].play(a), node, a); //Remplacer .play(action)
		}

		double reward = states[node].rollout(); //Remplacer Rollout()

		Backpropagation(node, reward);
	}

	Action SearchAction(int interactions)
	{
		for (int i = 0; i < interactions; i++)
		{
			RunIteration();
		}
		return BestAction();
	}

private:
	float _C = 1.414;

	std::vector<State> states;
	std::vector<int> parents;
	std::vector<Action> actions;
	std::vector<int> visits;
	std::vector<double> wins;

	std::vector<std::array<int, MAX_ACTIONS>> children;
	std::vector<int> childrenCount;

	std::vector<std::array<Action, MAX_ACTIONS>> untried;
	std::vector<int> untriedCount;

	int AddNode(State s, int parent, Action a)
	{
		int id = states.size();
		states.push_back(s);
		parents.push_back(parent);
		actions.push_back(a);
		visits.push_back(0);
		wins.push_back(0);

		children.emplace_back();
		childrenCount.push_back(0);

		untried.emplace_back();
		int count = states[id].legal_actions(untried.back()); //remplacer legal_action par les rules
		untriedCount.push_back(count);

		if (parent != -1)
		{
			int slot = childrenCount[parent]++;
			children[parent][slot] = id;
		}

		return id;
	}

	int SelectNode(int node)
	{
		int bestChild = -1;
		double bestScore = -1e9;
		double log_n = std::log(visits[node]);

		for (int i = 0; i < childrenCount[node]; i++)
		{
			int child = children[node][i];
			double score = CalculateUCB1(wins[child], visits[child], log_n);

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
			node = parents[node];
		}
	}

	Action BestAction()
	{
		int bestChild = -1;
		int maxVisits = -1;
		for (int i = 0; i < childrenCount[0]; ++i)
		{
			int child = children[0][i];
			if (visits[child] > maxVisits)
			{
				maxVisits = visits[child];
				bestChild = child;
			}
		}

		if (bestChild == -1)
			return (untriedCount[0] > 0) ? untried[0][0] : Action{};

		return actions[bestChild];
	}

	double CalculateUCB1 (double w, double n, double log_n) const
	{
		return (w / n) + _C * std::sqrt(log_n / n);
	}
};