# Sudoku Solver using Reinforcement Learning

This project implements a reinforcement learning agent that learns to solve Sudoku puzzles. The agent is trained using the Advantage Actor-Critic (A2C) algorithm from the OpenAI Baselines library.

## How It Works

The problem is modeled as a custom OpenAI Gym environment. The agent interacts with this environment by moving a cursor on the Sudoku grid and placing numbers.

### The Agent

The agent is controlled by a neural network that takes the current state of the Sudoku grid and the cursor's position as input. It outputs the best action to take in that state.

### Actions

The agent has a discrete action space of 13 possible actions:

- **Navigation (4 actions):** `move_up`, `move_down`, `move_left`, `move_right`. These actions move a cursor across the 9x9 grid.
- **Number Placement (9 actions):** `mark_1`, `mark_2`, ..., `mark_9`. These actions write the corresponding number in the cell currently selected by the cursor.

### State

The state is a representation of the Sudoku grid, including the current numbers and the position of the agent's cursor.

### Reward System

The agent is rewarded or penalized based on its actions:

- **Positive Reward:** A small positive reward is given for placing a correct number in an empty cell (a number that does not violate Sudoku rules).
- **Negative Reward (Penalty):**
  - A penalty is applied for placing an incorrect number.
  - A smaller penalty is given for trying to overwrite a pre-filled cell.
  - A very small penalty is applied for every move to encourage the agent to solve the puzzle efficiently.
- **Final Reward:** A large positive reward is given when the entire puzzle is solved correctly.

### Training

The agent is trained using the **A2C algorithm with rollouts**. During training, the agent plays thousands of Sudoku games, collecting experience (states, actions, rewards). This experience is used in "rollouts" to update the agent's policy, gradually teaching it the rules and strategies of Sudoku.

## Future Work

- Experiment with adding `checkpoint-set` and `checkpoint-restore` actions to allow the agent to save and revert to previous states, potentially enabling more complex exploration strategies.
