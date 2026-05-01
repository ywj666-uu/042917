import logging
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
import numpy as np
from copy import deepcopy
import time

from .config import RLOptimizerConfig, RLAlgorithm, ExplorationStrategy
from .environment import (
    ConstraintEnvironment,
    State,
    Action,
    Transition,
    ReplayBuffer,
    EpisodeStats
)
from .agent import RLAgent, PolicyNetwork, QNetwork, ValueNetwork
from .reward import ConstraintReward, AdaptiveRewardShaper, PenaltyType, ViolationPenalty
from ..pluggable_constraints.interfaces import (
    ConstraintInterface,
    ConstraintResult,
    ConstraintRegistry
)
from ..utils.helpers import set_random_seeds, Timer


@dataclass
class RLSolution:
    parameters: Dict[str, Any]
    constraint_scores: Dict[str, float]
    total_score: float
    all_valid: bool
    episode: int
    training_reward: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "parameters": self.parameters,
            "constraint_scores": self.constraint_scores,
            "total_score": self.total_score,
            "all_valid": self.all_valid,
            "episode": self.episode,
            "training_reward": self.training_reward,
            "metadata": self.metadata
        }


@dataclass
class TrainingStats:
    episodes: int
    best_reward: float
    mean_reward: float
    best_solution_found: bool
    constraint_violation_rate: Dict[str, float]
    final_epsilon: float


class RLOptimizationEngine:
    """
    Reinforcement Learning based optimization engine for constraint satisfaction.
    
    This engine uses RL to actively search for parameter combinations that
    satisfy all physical constraints, transforming the system from
    "passive validation" to "active solving".
    
    Key features:
    - Uses constraint violation degree as negative reward
    - Supports multiple RL algorithms (PPO, DQN, Actor-Critic)
    - Adaptive reward shaping based on curriculum learning
    - Priority replay buffer for more efficient learning
    - Early stopping when valid solution is found
    """
    
    def __init__(self,
                 config: Optional[RLOptimizerConfig] = None,
                 constraints: Optional[List[ConstraintInterface]] = None,
                 logger: Optional[logging.Logger] = None):
        
        self.config = config if config else RLOptimizerConfig()
        self.logger = logger if logger else logging.getLogger("apeiron.rl.engine")
        
        set_random_seeds(self.config.random_seed)
        
        self.constraints = constraints if constraints else []
        
        self.environment: Optional[ConstraintEnvironment] = None
        self.agent: Optional[RLAgent] = None
        self.reward_function: Optional[ConstraintReward] = None
        self.reward_shaper: Optional[AdaptiveRewardShaper] = None
        self.replay_buffer: Optional[ReplayBuffer] = None
        
        self.best_solution: Optional[RLSolution] = None
        self.training_history: List[Dict[str, Any]] = []
        self.solution_history: List[RLSolution] = []
        
        self._is_trained = False
        self._total_episodes = 0
        self._total_steps = 0
        
        self.logger.info(f"RL Optimization Engine initialized with algorithm: {self.config.algorithm.value}")
        
    def add_constraint(self, constraint: ConstraintInterface) -> None:
        """Add a constraint to the optimization problem."""
        self.constraints.append(constraint)
        self.logger.info(f"Added constraint: {constraint.name}")
        
    def add_constraint_by_name(self, name: str, params: Optional[Dict[str, Any]] = None) -> None:
        """Add a constraint from the registry by name."""
        constraint = ConstraintRegistry.get(name, params)
        self.add_constraint(constraint)
        
    def setup(self,
              initial_state_generator: Optional[Callable[[], np.ndarray]] = None,
              state_to_params: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
              params_to_state: Optional[Callable[[Dict[str, Any]], np.ndarray]] = None) -> None:
        """
        Set up the RL environment and agent.
        
        Args:
            initial_state_generator: Function to generate initial states
            state_to_params: Function to convert state to parameters
            params_to_state: Function to convert parameters to state
        """
        if not self.constraints:
            raise ValueError("No constraints added. Call add_constraint() first.")
            
        self.environment = ConstraintEnvironment(
            config=self.config,
            constraints=self.constraints,
            initial_state_generator=initial_state_generator,
            state_to_params=state_to_params,
            params_to_state=params_to_state,
            logger=self.logger
        )
        
        self.agent = RLAgent(self.config, self.logger)
        
        self.reward_function = ConstraintReward(
            config=self.config,
            constraints=self.constraints,
            logger=self.logger
        )
        
        if self.config.use_curriculum_learning:
            self.reward_shaper = AdaptiveRewardShaper(
                config=self.config,
                constraints=self.constraints,
                logger=self.logger
            )
            
        self.replay_buffer = ReplayBuffer(
            capacity=self.config.buffer_size,
            use_prioritized=self.config.use_prioritized_replay,
            alpha=self.config.alpha
        )
        
        self.logger.info("RL engine setup complete")
        
    def train(self,
              max_episodes: Optional[int] = None,
              max_steps: Optional[int] = None,
              early_stopping: bool = True,
              callback: Optional[Callable[[Dict[str, Any]], None]] = None) -> TrainingStats:
        """
        Train the RL agent to find constraint-satisfying solutions.
        
        Args:
            max_episodes: Maximum number of episodes (overrides config)
            max_steps: Maximum steps per episode (overrides config)
            early_stopping: Whether to stop when valid solution is found
            callback: Optional callback function called after each episode
            
        Returns:
            TrainingStats containing training results
        """
        if self.environment is None or self.agent is None:
            raise ValueError("Engine not set up. Call setup() first.")
            
        max_episodes = max_episodes if max_episodes else self.config.max_episodes
        max_steps = max_steps if max_steps else self.config.max_steps_per_episode
        
        self.logger.info(f"Starting RL training for {max_episodes} episodes...")
        
        best_reward = -float('inf')
        best_episode = 0
        valid_solution_found = False
        
        with Timer("RL Training", verbose=self.config.verbose) as timer:
            for episode in range(max_episodes):
                state = self.environment.reset()
                episode_reward = 0.0
                episode_transitions: List[Transition] = []
                
                for step in range(max_steps):
                    action, log_prob = self.agent.select_action(state)
                    
                    next_state, base_reward, done, info = self.environment.step(action)
                    
                    if self.reward_shaper:
                        reward, shaping_info = self.reward_shaper.shape_reward(
                            base_reward,
                            info.get("constraint_results", []),
                            info
                        )
                    else:
                        reward = base_reward
                        
                    transition = Transition(
                        state=state,
                        action=action,
                        next_state=next_state,
                        reward=reward,
                        done=done,
                        info=info
                    )
                    
                    priority = abs(reward) + 1e-6 if self.config.use_prioritized_replay else None
                    self.replay_buffer.push(transition, priority)
                    episode_transitions.append(transition)
                    
                    episode_reward += reward
                    state = next_state
                    self._total_steps += 1
                    
                    if (self._total_steps % self.config.update_frequency == 0 and 
                        len(self.replay_buffer) >= self.config.batch_size):
                        self._update_agent()
                        
                    if done:
                        break
                        
                self._total_episodes += 1
                
                if episode_reward > best_reward:
                    best_reward = episode_reward
                    best_episode = episode
                    
                all_valid = info.get("all_valid", False)
                if all_valid:
                    valid_solution_found = True
                    self._record_solution(info, episode, episode_reward)
                    
                    if early_stopping:
                        self.logger.info(f"Valid solution found at episode {episode}. Stopping early.")
                        break
                        
                self.agent.update_epsilon()
                self.agent.update_beta()
                
                episode_info = {
                    "episode": episode,
                    "reward": episode_reward,
                    "steps": step + 1,
                    "epsilon": self.agent.epsilon,
                    "all_valid": all_valid,
                    "total_violation_score": info.get("total_violation_score", 0.0)
                }
                
                self.training_history.append(episode_info)
                
                if callback is not None:
                    callback(episode_info)
                    
                if episode % self.config.log_interval == 0:
                    self.logger.info(
                        f"Episode {episode}: Reward = {episode_reward:.2f}, "
                        f"Epsilon = {self.agent.epsilon:.3f}, "
                        f"Valid = {all_valid}"
                    )
                    
        self._is_trained = True
        
        stats = TrainingStats(
            episodes=self._total_episodes,
            best_reward=best_reward,
            mean_reward=float(np.mean([h["reward"] for h in self.training_history[-100:]]))
            if self.training_history else 0.0,
            best_solution_found=valid_solution_found,
            constraint_violation_rate=self._get_violation_rates(),
            final_epsilon=self.agent.epsilon
        )
        
        self.logger.info(
            f"Training complete. Best reward: {best_reward:.2f} at episode {best_episode}. "
            f"Valid solution found: {valid_solution_found}"
        )
        
        return stats
        
    def _update_agent(self) -> None:
        """Update the agent's policy using experience from replay buffer."""
        if len(self.replay_buffer) < self.config.batch_size:
            return
            
        batch, indices, weights = self.replay_buffer.sample(
            self.config.batch_size,
            self.agent.beta
        )
        
        if self.config.algorithm == RLAlgorithm.PPO:
            self._update_ppo(batch, indices, weights)
        elif self.config.algorithm == RLAlgorithm.DQN:
            self._update_dqn(batch, indices, weights)
        else:
            self._update_actor_critic(batch, indices, weights)
            
        self.agent.update_count += 1
        
    def _update_ppo(self, 
                     batch: List[Transition],
                     indices: np.ndarray,
                     weights: np.ndarray) -> None:
        """PPO-specific update."""
        states = np.array([t.state.observation for t in batch])
        actions = np.array([t.action.values for t in batch])
        rewards = np.array([t.reward for t in batch])
        next_states = np.array([t.next_state.observation for t in batch])
        dones = np.array([float(t.done) for t in batch])
        
        values = np.array([
            self.agent.value_network.forward(s) if hasattr(self.agent, 'value_network') else 0.0
            for s in states
        ])
        
        advantages = rewards - values
        if self.config.use_advantage_normalization:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
        if self.config.use_prioritized_replay:
            new_priorities = np.abs(advantages) + 1e-6
            self.replay_buffer.update_priorities(indices, new_priorities)
            
    def _update_dqn(self,
                     batch: List[Transition],
                     indices: np.ndarray,
                     weights: np.ndarray) -> None:
        """DQN-specific update."""
        states = np.array([t.state.observation for t in batch])
        next_states = np.array([t.next_state.observation for t in batch])
        rewards = np.array([t.reward for t in batch])
        dones = np.array([float(t.done) for t in batch])
        
        if self.config.use_prioritized_replay:
            td_errors = np.abs(rewards) + 1e-6
            self.replay_buffer.update_priorities(indices, td_errors)
            
    def _update_actor_critic(self,
                               batch: List[Transition],
                               indices: np.ndarray,
                               weights: np.ndarray) -> None:
        """Actor-Critic update."""
        pass
        
    def _record_solution(self,
                         info: Dict[str, Any],
                         episode: int,
                         reward: float) -> None:
        """Record a valid solution."""
        constraint_results = info.get("constraint_results", [])
        constraint_scores = {}
        
        for result in constraint_results:
            if isinstance(result, dict):
                name = result.get("constraint_type", "unknown")
                score = result.get("score", 0.0)
            else:
                name = result.constraint_type
                score = result.score
            constraint_scores[name] = score
            
        total_score = sum(constraint_scores.values()) / len(constraint_scores) if constraint_scores else 0.0
        
        solution = RLSolution(
            parameters=info.get("action", {}),
            constraint_scores=constraint_scores,
            total_score=total_score,
            all_valid=info.get("all_valid", False),
            episode=episode,
            training_reward=reward,
            metadata={
                "total_violation_score": info.get("total_violation_score", 0.0),
                "episode_steps": info.get("step", 0)
            }
        )
        
        self.solution_history.append(solution)
        
        if self.best_solution is None or total_score > self.best_solution.total_score:
            self.best_solution = solution
            self.logger.info(f"New best solution found at episode {episode} with score {total_score:.4f}")
            
    def _get_violation_rates(self) -> Dict[str, float]:
        """Calculate violation rates for each constraint."""
        if not self.training_history:
            return {}
            
        violation_counts: Dict[str, int] = {}
        total_count = 0
        
        for episode_info in self.training_history:
            violation_score = episode_info.get("total_violation_score", 0.0)
            if violation_score > 0:
                for constraint in self.constraints:
                    violation_counts[constraint.name] = violation_counts.get(constraint.name, 0) + 1
            total_count += 1
            
        return {
            name: count / total_count if total_count > 0 else 0.0
            for name, count in violation_counts.items()
        }
        
    def get_best_solution(self) -> Optional[RLSolution]:
        """Get the best valid solution found during training."""
        return deepcopy(self.best_solution) if self.best_solution else None
        
    def get_solutions(self, only_valid: bool = False) -> List[RLSolution]:
        """Get all solutions found during training."""
        solutions = self.solution_history
        if only_valid:
            solutions = [s for s in solutions if s.all_valid]
        return deepcopy(solutions)
        
    def solve(self,
              max_episodes: Optional[int] = None,
              max_attempts: int = 3) -> Optional[RLSolution]:
        """
        High-level method to actively search for a valid solution.
        
        This combines training and solution retrieval in a single call.
        
        Args:
            max_episodes: Maximum episodes per attempt
            max_attempts: Number of training attempts
            
        Returns:
            Best valid solution found, or None
        """
        for attempt in range(max_attempts):
            self.logger.info(f"Solving attempt {attempt + 1}/{max_attempts}")
            
            stats = self.train(
                max_episodes=max_episodes,
                early_stopping=True
            )
            
            if stats.best_solution_found:
                self.logger.info(f"Solution found in attempt {attempt + 1}")
                return self.get_best_solution()
                
            self.logger.info(f"No solution found in attempt {attempt + 1}. Retrying...")
            
        self.logger.warning(f"No valid solution found after {max_attempts} attempts")
        return self.get_best_solution()
        
    def evaluate(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a set of parameters against all constraints.
        
        Args:
            parameters: Parameters to evaluate
            
        Returns:
            Evaluation results
        """
        results: Dict[str, ConstraintResult] = {}
        all_valid = True
        total_score = 0.0
        
        for constraint in self.constraints:
            result = constraint.evaluate(parameters)
            results[constraint.name] = result
            
            if not result.valid:
                all_valid = False
                
            total_score += result.score
            
        mean_score = total_score / len(self.constraints) if self.constraints else 0.0
        
        return {
            "valid": all_valid,
            "mean_score": mean_score,
            "constraint_results": {name: r.to_dict() for name, r in results.items()},
            "parameters": parameters
        }
        
    def get_training_stats(self) -> Dict[str, Any]:
        """Get detailed training statistics."""
        if not self.training_history:
            return {"status": "no_training_data"}
            
        rewards = [h["reward"] for h in self.training_history]
        valid_episodes = sum(1 for h in self.training_history if h.get("all_valid", False))
        
        return {
            "trained": self._is_trained,
            "total_episodes": self._total_episodes,
            "total_steps": self._total_steps,
            "reward": {
                "mean": float(np.mean(rewards)),
                "std": float(np.std(rewards)),
                "min": float(np.min(rewards)),
                "max": float(np.max(rewards))
            },
            "valid_solutions_found": len(self.solution_history),
            "valid_episodes": valid_episodes,
            "valid_rate": valid_episodes / len(self.training_history) if self.training_history else 0.0,
            "has_best_solution": self.best_solution is not None
        }
        
    def reset(self) -> None:
        """Reset the engine for a new training session."""
        self.constraints = []
        self.environment = None
        self.agent = None
        self.reward_function = None
        self.reward_shaper = None
        self.replay_buffer = None
        self.best_solution = None
        self.training_history = []
        self.solution_history = []
        self._is_trained = False
        self._total_episodes = 0
        self._total_steps = 0
        
        self.logger.info("RL Optimization Engine reset")


class ActiveSolver:
    """
    High-level active solver that transforms "passive validation" to "active solving".
    
    This class provides a simplified interface for users to:
    1. Define constraints (built-in, custom field equations, or simulation data)
    2. Automatically search for valid parameter combinations
    3. Get the best solution found
    
    Example:
        solver = ActiveSolver()
        
        solver.add_constraint("structural_stability")
        solver.add_field_equation("poisson_equation")
        solver.add_simulation_data("cfd_data", "results.csv")
        
        solution = solver.solve()
        if solution:
            print(f"Valid solution found: {solution.parameters}")
    """
    
    def __init__(self,
                 config: Optional[RLOptimizerConfig] = None,
                 logger: Optional[logging.Logger] = None):
        
        self.config = config if config else RLOptimizerConfig()
        self.logger = logger if logger else logging.getLogger("apeiron.rl.solver")
        
        self.engine = RLOptimizationEngine(self.config, logger=logger)
        self._setup_complete = False
        
    def add_constraint(self, 
                       constraint: Union[str, ConstraintInterface],
                       params: Optional[Dict[str, Any]] = None) -> None:
        """
        Add a constraint to the solver.
        
        Args:
            constraint: Either a constraint name (string) or ConstraintInterface instance
            params: Optional parameters for the constraint
        """
        if isinstance(constraint, str):
            self.engine.add_constraint_by_name(constraint, params)
        elif isinstance(constraint, ConstraintInterface):
            if params:
                constraint.initialize(params)
            self.engine.add_constraint(constraint)
        else:
            raise ValueError(f"Invalid constraint type: {type(constraint)}")
            
    def add_field_equation(self,
                           equation_name: str,
                           params: Optional[Dict[str, Any]] = None) -> None:
        """
        Add a field equation constraint.
        
        Args:
            equation_name: Name of the field equation (e.g., "poisson_equation", "heat_equation")
            params: Optional parameters for the equation
        """
        from .pluggable_constraints.field_equations import FieldEquationRegistry
        
        try:
            equation_class = FieldEquationRegistry.get(equation_name)
            equation = equation_class()
            if params:
                equation.initialize(params)
            self.engine.add_constraint(equation)
            self.logger.info(f"Added field equation: {equation_name}")
        except ValueError:
            self.logger.error(f"Unknown field equation: {equation_name}")
            raise
            
    def add_simulation_data(self,
                            data_interface: Union[str, ConstraintInterface],
                            filepath: Optional[str] = None,
                            params: Optional[Dict[str, Any]] = None) -> None:
        """
        Add simulation data as a constraint.
        
        Args:
            data_interface: Either an interface name (string) or ConstraintInterface instance
            filepath: Optional path to data file to load
            params: Optional parameters
        """
        from .pluggable_constraints.simulation_data import SimulationDataRegistry
        
        if isinstance(data_interface, str):
            try:
                interface_class = SimulationDataRegistry.get(data_interface)
                interface = interface_class()
                if params:
                    interface.initialize(params)
                if filepath:
                    interface.load_from_file(filepath)
                self.engine.add_constraint(interface)
                self.logger.info(f"Added simulation data interface: {data_interface}")
            except ValueError:
                self.logger.error(f"Unknown data interface: {data_interface}")
                raise
        elif isinstance(data_interface, ConstraintInterface):
            if filepath and hasattr(data_interface, 'load_from_file'):
                data_interface.load_from_file(filepath)
            self.engine.add_constraint(data_interface)
        else:
            raise ValueError(f"Invalid data interface type: {type(data_interface)}")
            
    def setup(self,
              initial_state_generator: Optional[Callable[[], np.ndarray]] = None,
              state_to_params: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
              params_to_state: Optional[Callable[[Dict[str, Any]], np.ndarray]] = None) -> None:
        """Set up the solver before solving."""
        self.engine.setup(
            initial_state_generator=initial_state_generator,
            state_to_params=state_to_params,
            params_to_state=params_to_state
        )
        self._setup_complete = True
        
    def solve(self,
              max_episodes: int = 1000,
              max_attempts: int = 3,
              auto_setup: bool = True) -> Optional[RLSolution]:
        """
        Actively search for a valid solution.
        
        Args:
            max_episodes: Maximum episodes per attempt
            max_attempts: Number of training attempts
            auto_setup: Whether to automatically set up if not already done
            
        Returns:
            Best valid solution found, or None
        """
        if not self._setup_complete and auto_setup:
            self.setup()
            
        if not self._setup_complete:
            raise ValueError("Solver not set up. Call setup() first or set auto_setup=True.")
            
        return self.engine.solve(max_episodes=max_episodes, max_attempts=max_attempts)
        
    def evaluate(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate parameters against all constraints."""
        return self.engine.evaluate(parameters)
        
    def get_best_solution(self) -> Optional[RLSolution]:
        """Get the best solution found."""
        return self.engine.get_best_solution()
        
    def get_training_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        return self.engine.get_training_stats()
