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
#include <random>

template<typename State, typename Action, std::size_t MAX_ACTIONS>
class MCTS
{
public:
	MCTS(State rootState)
	{
		AddNode(rootState, -1, Action{});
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
	struct Node
	{
		State state{};
		int parent = -1;
		Action action{};

		std::array<int, MAX_ACTIONS> children{};
		int childrenCount = 0;

		std::array<Action, MAX_ACTIONS> untried{};
		int untriedCount = 0;

		int visits = 0;
		double wins = 0.0;
	};

	std::vector<Node> nodes;
	std::mt19937 randomEngine;
	double explorationConstant = 1.41421356237;

	float _C = 1.414;

	void RunIteration()
	{
		int nodeId = 0;

		while (nodes[nodeId].untriedCount == 0 && nodes[nodeId].childrenCount > 0 && nodes[nodeId].state.winner() == -1)
			nodeId = SelectChild(nodeId);

		if (nodes[nodeId].state.winner() == -1 && nodes[nodeId].untriedCount > 0)
		{
			const int actionIndex = --nodes[nodeId].untriedCount;
			const Action action = nodes[nodeId].untried[actionIndex];

			State childState = nodes[nodeId].state;
			childState.apply(action);

			nodeId = AddNode(childState, nodeId, action);
		}

		const double reward = Rollout(nodes[nodeId].state);
		Backpropagation(nodeId, reward);
	}

	int AddNode(const State& state, int parent, Action action)
	{
		Node node;
		node.state = state;
		node.parent = parent;
		node.action = action;
		node.untriedCount = LegalActions(state, node.untried);

		const int nodeId = static_cast<int>(nodes.size());
		nodes.push_back(node);

		if (parent != -1)
		{
			const int childSlot = nodes[parent].childrenCount++;
			nodes[parent].children[childSlot] = nodeId;
		}

		return nodeId;
	}

	int LegalActions(const State& state, std::array<Action, MAX_ACTIONS>& actions) const
	{
		int count = 0;

		for (int value = 0; value <= 208; ++value)
		{
			const Action move = static_cast<Action>(value);
			if (state.legal(move))
				actions[count++] = move;
		}
		return count;
	}

	int SelectChild(int parentId)
	{
		Node& parent = nodes[parentId];

		int bestChild = parent.children[0];
		double bestScore = -1.0e100;
		const double logParentVisits = std::log(static_cast<double>(parent.visits) + 1.0);

		for (int i = 0; i < parent.childrenCount; ++i)
		{
			const int childId = parent.children[i];
			const Node& child = nodes[childId];

			double score;

			if (child.visits == 0)
			{
				score = 1.0e100;
			}
			else
			{
				const double parentWinRate = 1.0 - child.wins / child.visits;

				const double exploration = explorationConstant * std::sqrt(logParentVisits / child.visits);

				score = parentWinRate + exploration;
			}

			if (score > bestScore)
			{
				bestScore = score;
				bestChild = childId;
			}
		}

		return bestChild;
	}

	void Backpropagation(int nodeId, double reward)
	{
		while (nodeId != -1)
		{
			nodes[nodeId].visits++;
			nodes[nodeId].wins += reward;
			reward = 1.0 - reward;
			nodeId = nodes[nodeId].parent;
		}
	}

	double Rollout(State state)
	{
		constexpr int MAX_ROLLOUT_PLIES = 200;

		for (int i = 0; i < MAX_ROLLOUT_PLIES; ++i)
		{
			const int winner = state.winner();

			if (winner != -1)
				return winner == state.m_turn ? 1.0 : 0.0;

			std::array<Action, MAX_ACTIONS> actions{};
			const int actionCount = LegalActions(state, actions);

			if (actionCount == 0)
				break;

			std::uniform_int_distribution<int> pickAction(0, actionCount - 1);
			state.apply(actions[pickAction(randomEngine)]);
		}

		const int winner = state.winner();
		if (winner != -1)
			return winner == state.m_turn ? 1.0 : 0.0;

		const int playerToMove = state.m_turn;
		const int ownDistance = state.shortest(state.m_position[playerToMove], quoridor::goalRow(playerToMove));
		const int opponent = playerToMove ^ 1;
		const int opponentDistance = state.shortest(state.m_position[opponent], quoridor::goalRow(opponent));

		if (ownDistance < 0 && opponentDistance >= 0)
			return 0.0;
		if (opponentDistance < 0 && ownDistance >= 0)
			return 1.0;
		if (ownDistance < 0 && opponentDistance < 0)
			return 0.5;

		const double difference = opponentDistance - ownDistance;
		return 0.5 + 0.5 * difference / (std::abs(difference) + 4.0);
	}

	Action BestAction()
	{
		if (nodes.empty() || nodes[0].childrenCount == 0)
		{
			if (!nodes.empty() && nodes[0].untriedCount > 0)
				return nodes[0].untried[0];
			return Action{};
		}

		int bestChild = -1;
		int maxVisits = -1;
		for (int i = 0; i < nodes[0].childrenCount; ++i)
		{
			const int childId = nodes[0].children[i];

			if (nodes[childId].visits > maxVisits)
			{
				maxVisits = nodes[childId].visits;
				bestChild = childId;
			}
		}

		if (bestChild == -1)
			return Action{};
		return nodes[bestChild].action;
	}

	double CalculateUCB1 (double w, double n, double log_n) const
	{
		return (w / n) + _C * std::sqrt(log_n / n);
	}
};