import numpy as np
import os
import csv
from datetime import datetime
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import A2C
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback
import matplotlib.pyplot as plt

class EpisodeLogCallback(BaseCallback):
    """
    A custom callback that logs episode information to a CSV file.
    """
    def __init__(self, filename, verbose=0):
        super(EpisodeLogCallback, self).__init__(verbose)
        self.filename = filename
        self.csvfile = open(self.filename, 'w', newline='')
        self.writer = csv.writer(self.csvfile)
        self.writer.writerow(['episode', 'solved', 'steps', 'total_reward'])
        self.episodes = 0
        self.steps = 0
        self.total_reward = 0

    def _on_step(self) -> bool:
        self.steps += 1
        self.total_reward += self.locals['rewards'][0]
        # Check for the end of an episode
        if self.locals['dones'][0]:
            self.episodes += 1
            solved = self.training_env.get_attr('board')[0].is_solved()
            self.writer.writerow([self.episodes, solved, self.steps, self.total_reward])
            print(f"Training Episode {self.episodes}: Solved={solved}, Steps={self.steps}, Reward={self.total_reward:.2f}")
            self.steps = 0
            self.total_reward = 0
        return True

    def __del__(self):
        self.csvfile.close()

class Board:
    def __init__(self, puzzle=None):
        if puzzle is None:
            self.grid = np.zeros((9, 9), dtype=int)
        else:
            self.grid = np.array(puzzle)
        self.initial_puzzle = self.grid.copy()

    def is_valid(self, row, col, num):
        # Check if the number is already in the row or column
        if num in self.grid[row, :] or num in self.grid[:, col]:
            return False

        # Check if the number is in the 3x3 subgrid
        start_row, start_col = 3 * (row // 3), 3 * (col // 3)
        subgrid = self.grid[start_row:start_row + 3, start_col:start_col + 3]
        if num in subgrid:
            return False

        row_ok = num not in self.grid[row, :]
        col_ok = num not in self.grid[:, col]
        subgrid_ok = num not in subgrid

        return row_ok and col_ok and subgrid_ok

    def place_number(self, row, col, num):
        if self.initial_puzzle[row, col] == 0:
            if self.is_valid(row, col, num):
                self.grid[row, col] = num
                return "valid"
            else:
                return "invalid"
        return "pre-filled"

    def is_solved(self):
        # Check for any empty cells
        if 0 in self.grid:
            return False
        
        # Check all rows, columns, and 3x3 subgrids for validity
        for i in range(9):
            if not self._is_unit_valid(self.grid[i, :]) or not self._is_unit_valid(self.grid[:, i]):
                return False

        for i in range(0, 9, 3):
            for j in range(0, 9, 3):
                subgrid = self.grid[i:i+3, j:j+3].flatten()
                if not self._is_unit_valid(subgrid):
                    return False
        
        return True

    def _is_unit_valid(self, unit):
        unit = unit[unit != 0]
        return len(unit) == len(set(unit))

    def __str__(self):
        board_str = ""
        for i in range(9):
            if i % 3 == 0 and i != 0:
                board_str += "- - - - - - - - - - - \n"
            for j in range(9):
                if j % 3 == 0 and j != 0:
                    board_str += "| "
                board_str += str(self.grid[i, j]) + " "
            board_str += "\n"
        return board_str

class Agent:
    def __init__(self, board):
        self.board = board
        self.row, self.col = 0, 0

    def move(self, direction):
        if direction == "up":
            self.row = (self.row - 1) % 9
        elif direction == "down":
            self.row = (self.row + 1) % 9
        elif direction == "left":
            self.col = (self.col - 1) % 9
        elif direction == "right":
            self.col = (self.col + 1) % 9

    def mark(self, number):
        return self.board.place_number(self.row, self.col, number)

def _is_safe(grid, row, col, num):
    """Checks if it's safe to place a number in a given cell for board generation."""
    return (num not in grid[row, :] and
            num not in grid[:, col] and
            num not in grid[row - row % 3:row - row % 3 + 3, col - col % 3:col - col % 3 + 3])

def _fill_grid(grid):
    """Recursively fills the Sudoku grid using backtracking."""
    for i in range(81):
        row, col = i // 9, i % 9
        if grid[row, col] == 0:
            numbers = np.arange(1, 10)
            np.random.shuffle(numbers)
            for num in numbers:
                if _is_safe(grid, row, col, num):
                    grid[row, col] = num
                    if _fill_grid(grid):
                        return True
                    grid[row, col] = 0
            return False
    return True

def create_board(percent_hide=0.5):
    """
    Creates a solved Sudoku board and then removes a percentage of cells.
    
    Args:
        percent_hide (float): The percentage of cells to hide (0.0 to 1.0).
    
    Returns:
        numpy.ndarray: A Sudoku puzzle with some cells hidden.
    """
    # 1. Create a solved board
    grid = np.zeros((9, 9), dtype=int)
    _fill_grid(grid)
    
    # 2. Remove some cells
    num_to_hide = int(81 * percent_hide)
    indices_to_hide = np.random.choice(81, num_to_hide, replace=False)
    
    puzzle = grid.flatten()
    puzzle[indices_to_hide] = 0
    
    return puzzle.reshape((9, 9))

def print_board_with_cursor(board, agent):
    """Prints the board with a cursor indicating the agent's position."""
    board_str = ""
    for i in range(9):
        if i % 3 == 0 and i != 0:
            board_str += "-------------------------\n"
        for j in range(9):
            if j % 3 == 0 and j != 0:
                board_str += "| "
            
            cell = str(board.grid[i, j]) if board.grid[i, j] != 0 else '.'
            if (i, j) == (agent.row, agent.col):
                board_str += f"[{cell}] "
            else:
                board_str += f" {cell}  "
        board_str += "\n"
    print(board_str)

def play_human_game(puzzle):
    """Allows a human to play the Sudoku game."""
    board = Board(puzzle)
    agent = Agent(board)

    # Create episodes directory if it doesn't exist
    if not os.path.exists('episodes'):
        os.makedirs('episodes')

    # Setup CSV logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"episodes/ep_{timestamp}.csv"
    
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = ['action', 'row', 'col', 'value', 'result', 'board_state']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        while not board.is_solved():
            print_board_with_cursor(board, agent)
            action_input = input("Move (w/a/s/d), Mark (1-9), Quit (q): ").lower()

            log_entry = {
                'row': agent.row, 
                'col': agent.col, 
                'value': None, 
                'result': '', 
                'board_state': board.grid.flatten().tolist()
            }

            if action_input in ['w', 'a', 's', 'd']:
                move_map = {'w': 'up', 'a': 'left', 's': 'down', 'd': 'right'}
                agent.move(move_map[action_input])
                log_entry['action'] = move_map[action_input]
            elif action_input.isdigit() and 1 <= int(action_input) <= 9:
                number = int(action_input)
                result = agent.mark(number)
                log_entry['action'] = 'mark'
                log_entry['value'] = number
                log_entry['result'] = result
                print(f"Result: {result}")
            elif action_input == 'q':
                print("Quitting game.")
                break
            else:
                print("Invalid input.")
                continue
            
            writer.writerow(log_entry)

        if board.is_solved():
            print("\nCongratulations! You solved the puzzle!")
        else:
            print("\nGame over.")
        
        print(board)

class SudokuEnv(gym.Env):
    def __init__(self, puzzle=None, max_steps=500):
        super(SudokuEnv, self).__init__()
        self.puzzle = puzzle
        self.board = Board(self.puzzle)
        self.agent = Agent(self.board)
        self.max_steps = max_steps
        
        # Action space: 4 moves + 9 numbers
        self.action_space = spaces.Discrete(13)
        
        # Observation space: 9x9 grid + 2 for cursor position
        self.observation_space = spaces.Dict({
            "board": spaces.Box(low=0, high=9, shape=(9, 9), dtype=int),
            "cursor": spaces.Box(low=0, high=8, shape=(2,), dtype=int)
        })
        
        self.reset()

    def reset(self, seed=None, options=None):
        if self.puzzle is None:
            self.board = Board(create_board(percent_hide=0.6))
        else:
            self.board = Board(self.puzzle.copy())
        self.agent = Agent(self.board)
        self.current_step = 0
        return self._get_obs(), {}

    def step(self, action):
        self.current_step += 1
        reward = 0
        terminated = False
        info = {}

        if action < 4:  # Move actions
            moves = ["up", "down", "left", "right"]
            self.agent.move(moves[action])
            reward = -0.01  # Small penalty for moving
        else:  # Mark actions
            number = action - 3
            result = self.agent.mark(number)
            if result == "valid":
                reward = 0.1
            elif result == "invalid":
                reward = -0.2
            elif result == "pre-filled":
                reward = -0.1

        if self.board.is_solved():
            reward = 10.0
            terminated = True

        truncated = self.current_step >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        return {
            "board": self.board.grid,
            "cursor": np.array([self.agent.row, self.agent.col])
        }

    def render(self, mode='human'):
        print_board_with_cursor(self.board, self.agent)

def train_and_test_agent(train_episodes=50, test_episodes=50):
    """Trains and tests the Sudoku agent."""
    # Create directories if they don't exist
    if not os.path.exists('models'):
        os.makedirs('models')
    if not os.path.exists('episodes'):
        os.makedirs('episodes')

    # --- Training Phase ---
    print("--- Starting Training ---")
    env = SudokuEnv()
    # Check the environment
    check_env(env)

    model = A2C("MultiInputPolicy", env, verbose=0)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    train_filename = f"episodes/train_log_{timestamp}.csv"
    
    # Set up the callback
    log_callback = EpisodeLogCallback(filename=train_filename)

    # The model.learn() method handles the training loop, including using rewards.
    # We estimate total_timesteps. A good starting point is num_episodes * average_steps_per_episode.
    # Let's assume an average of 200 steps per episode for now.
    total_timesteps = train_episodes * 200
    model.learn(total_timesteps=total_timesteps, callback=log_callback)
    
    print("\n--- Training Complete ---")

    # --- Testing Phase ---
    print("\n--- Starting Testing ---")
    wins = 0
    test_filename = f"episodes/test_log_{timestamp}.csv"

    with open(test_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['episode', 'solved', 'steps', 'total_reward'])

        for i in range(test_episodes):
            obs, _ = env.reset()
            done = False
            steps = 0
            total_reward = 0
            while not done:
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated
                steps += 1
            
            solved = env.board.is_solved()
            if solved:
                wins += 1
            writer.writerow([i + 1, solved, steps, total_reward])
            print(f"Testing Episode {i+1}: Solved={solved}, Steps={steps}, Reward={total_reward:.2f}")

    win_pct = (wins / test_episodes) * 100
    print(f"\nTesting Complete. Win Percentage: {win_pct:.2f}%")

    # --- Save Model ---
    model_filename = f"models/model_train-{train_episodes}_test-{test_episodes}_win-{win_pct:.0f}.zip"
    model.save(model_filename)
    print(f"Model saved to {model_filename}")

    # --- Plotting ---
    plot_rewards(train_filename, f"Training Rewards (Train Episodes: {train_episodes})")
    plot_rewards(test_filename, f"Testing Rewards (Test Episodes: {test_episodes})")

def plot_rewards(filename, title):
    """Plots the total rewards per episode from a CSV log file."""
    episodes = []
    rewards = []
    with open(filename, 'r') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            episodes.append(int(row['episode']))
            rewards.append(float(row['total_reward']))
    
    plt.figure(figsize=(12, 6))
    plt.plot(episodes, rewards, label='Total Reward per Episode')
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    plot_filename = os.path.splitext(filename)[0] + '.png'
    plt.savefig(plot_filename)
    print(f"Plot saved to {plot_filename}")

if __name__ == "__main__":
    # Uncomment the line below to play the game as a human
    # play_human_game(create_board(percent_hide=0.3))
    
    # Train and test the agent
    train_and_test_agent()
