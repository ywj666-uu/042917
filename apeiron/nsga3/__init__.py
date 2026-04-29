import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import time
import warnings
import copy

from ..pinn.config import NSGA3Config, DesignObjective


logger = logging.getLogger("apeiron.nsga3")


class CrossoverType(Enum):
    SIMULATED_BINARY = "sbx"
    UNIFORM = "uniform"
    BLEND = "blend"


class MutationType(Enum):
    POLYNOMIAL = "polynomial"
    GAUSSIAN = "gaussian"
    UNIFORM = "uniform"
    GRADIENT_GUIDED = "gradient_guided"


class SelectionType(Enum):
    TOURNAMENT = "tournament"
    ROULETTE = "roulette"
    RANK = "rank"


@dataclass
class Individual:
    """
    Individual in the NSGA-III population.
    
    Represents a single candidate solution with:
    - variables: Design variables to be optimized
    - objectives: Objective values (to be minimized/maximized)
    - constraints: Constraint violation scores
    - rank: Non-dominated rank (lower is better)
    - crowding_distance: For diversity preservation
    """
    
    variables: np.ndarray
    objectives: np.ndarray = field(default_factory=lambda: np.array([]))
    constraints: np.ndarray = field(default_factory=lambda: np.array([]))
    
    rank: int = 0
    crowding_distance: float = 0.0
    reference_point_association: int = -1
    
    fitness: float = 0.0
    constraint_violation: float = 0.0
    
    evaluated: bool = False
    gradient: Optional[np.ndarray] = None
    
    def __lt__(self, other: "Individual") -> bool:
        """Comparison based on rank and crowding distance."""
        if self.rank != other.rank:
            return self.rank < other.rank
        else:
            return self.crowding_distance > other.crowding_distance
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Individual):
            return NotImplemented
        return np.allclose(self.variables, other.variables)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "variables": self.variables.tolist() if len(self.variables) > 0 else [],
            "objectives": self.objectives.tolist() if len(self.objectives) > 0 else [],
            "constraints": self.constraints.tolist() if len(self.constraints) > 0 else [],
            "rank": self.rank,
            "crowding_distance": self.crowding_distance,
            "reference_point_association": self.reference_point_association,
            "fitness": self.fitness,
            "constraint_violation": self.constraint_violation,
            "evaluated": self.evaluated,
        }


@dataclass
class ParetoFront:
    """
    Pareto front from multi-objective optimization.
    
    Contains all non-dominated solutions found during optimization.
    """
    
    individuals: List[Individual] = field(default_factory=list)
    generation: int = 0
    
    def get_objectives_matrix(self) -> np.ndarray:
        """Get matrix of objective values for all individuals."""
        if not self.individuals:
            return np.array([])
        return np.array([ind.objectives for ind in self.individuals])
    
    def get_variables_matrix(self) -> np.ndarray:
        """Get matrix of variable values for all individuals."""
        if not self.individuals:
            return np.array([])
        return np.array([ind.variables for ind in self.individuals])
    
    def get_best_by_objective(self, objective_idx: int, minimize: bool = True) -> Individual:
        """Get best individual for a specific objective."""
        if not self.individuals:
            raise ValueError("Empty Pareto front")
        
        sorted_indices = np.argsort([ind.objectives[objective_idx] for ind in self.individuals])
        if minimize:
            return self.individuals[sorted_indices[0]]
        else:
            return self.individuals[sorted_indices[-1]]
    
    def get_compromise_solution(self, weights: Optional[np.ndarray] = None) -> Individual:
        """
        Get compromise solution using weighted sum or closest to utopia point.
        
        Args:
            weights: Optional weights for each objective
            
        Returns:
            Best compromise solution
        """
        if not self.individuals:
            raise ValueError("Empty Pareto front")
        
        objectives = self.get_objectives_matrix()
        
        utopia_point = np.min(objectives, axis=0)
        nadir_point = np.max(objectives, axis=0)
        
        if weights is None:
            weights = np.ones(len(utopia_point)) / len(utopia_point)
        
        normalized = (objectives - utopia_point) / (nadir_point - utopia_point + 1e-10)
        
        distances = np.sqrt(np.sum((weights * normalized) ** 2, axis=1))
        best_idx = np.argmin(distances)
        
        return self.individuals[best_idx]
    
    def filter_by_constraint(self, max_violation: float = 0.0) -> "ParetoFront":
        """Filter individuals by constraint violation."""
        filtered = [ind for ind in self.individuals if ind.constraint_violation <= max_violation]
        return ParetoFront(individuals=filtered, generation=self.generation)
    
    def size(self) -> int:
        return len(self.individuals)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "generation": self.generation,
            "size": len(self.individuals),
            "individuals": [ind.to_dict() for ind in self.individuals],
            "objectives": self.get_objectives_matrix().tolist() if self.individuals else [],
            "variables": self.get_variables_matrix().tolist() if self.individuals else [],
        }


@dataclass
class NSGA3Result:
    """Result from NSGA-III optimization."""
    
    pareto_front: ParetoFront
    final_population: List[Individual]
    
    generations: int
    training_time: float
    
    convergence_history: List[Dict[str, float]]
    diversity_history: List[Dict[str, float]]
    
    best_individual: Optional[Individual]
    
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "pareto_front": self.pareto_front.to_dict(),
            "final_population_size": len(self.final_population),
            "generations": self.generations,
            "training_time": self.training_time,
            "convergence_history": self.convergence_history,
            "diversity_history": self.diversity_history,
            "best_individual": self.best_individual.to_dict() if self.best_individual else None,
            "metadata": self.metadata,
        }


class ReferencePoint:
    """
    Reference point for NSGA-III.
    
    NSGA-III uses reference points to maintain diversity in many-objective optimization.
    """
    
    def __init__(self, coordinates: np.ndarray, index: int):
        self.coordinates = coordinates
        self.index = index
        self.associated_individuals: List[Individual] = []
        self.closest_individual: Optional[Individual] = None
        self.min_distance: float = float('inf')
    
    def reset(self) -> None:
        """Reset associations for new generation."""
        self.associated_individuals = []
        self.closest_individual = None
        self.min_distance = float('inf')


class ReferencePointGenerator:
    """
    Generator for reference points in NSGA-III.
    
    Uses Das-Dennis method to generate systematically distributed
    reference points on the hyperplane.
    """
    
    @staticmethod
    def generate(num_objectives: int, num_divisions: int = 12) -> np.ndarray:
        """
        Generate reference points using Das-Dennis method.
        
        Args:
            num_objectives: Number of objectives
            num_divisions: Number of divisions per objective
            
        Returns:
            Array of reference point coordinates
        """
        if num_objectives == 1:
            return np.array([[0.0], [1.0]])
        
        points = []
        ReferencePointGenerator._recursive_generate(
            num_objectives, num_divisions, 0, [], points
        )
        
        return np.array(points) / num_divisions
    
    @staticmethod
    def _recursive_generate(num_objectives: int, 
                           remaining: int, 
                           start: int,
                           current: List[float],
                           points: List[List[float]]):
        """Recursive helper for Das-Dennis method."""
        if len(current) == num_objectives - 1:
            point = current + [remaining]
            points.append(point)
            return
        
        for i in range(remaining + 1):
            ReferencePointGenerator._recursive_generate(
                num_objectives, remaining - i, i, current + [i], points
            )


class NSGA3Operators:
    """
    Evolutionary operators for NSGA-III.
    
    Implements selection, crossover, and mutation operations.
    """
    
    def __init__(self, config: NSGA3Config):
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        
        self.crossover_type = CrossoverType.SIMULATED_BINARY
        self.mutation_type = MutationType.POLYNOMIAL
        
        if config.variable_bounds:
            self.lower_bounds = np.array([b[0] for b in config.variable_bounds])
            self.upper_bounds = np.array([b[1] for b in config.variable_bounds])
        else:
            self.lower_bounds = None
            self.upper_bounds = None
    
    def set_bounds(self, lower: np.ndarray, upper: np.ndarray) -> None:
        """Set variable bounds for mutation and crossover."""
        self.lower_bounds = lower
        self.upper_bounds = upper
    
    def select(self, 
               population: List[Individual],
               selection_size: int) -> List[Individual]:
        """
        Select individuals from population using tournament selection.
        
        Args:
            population: Current population
            selection_size: Number of individuals to select
            
        Returns:
            Selected individuals
        """
        if self.config.selection_type == "tournament":
            return self._tournament_selection(population, selection_size)
        else:
            return self._tournament_selection(population, selection_size)
    
    def _tournament_selection(self,
                              population: List[Individual],
                              selection_size: int) -> List[Individual]:
        """Tournament selection based on rank and crowding distance."""
        selected = []
        
        for _ in range(selection_size):
            candidates = self.rng.choice(
                population, 
                size=self.config.tournament_size,
                replace=False
            )
            
            winner = min(candidates, key=lambda ind: (ind.rank, -ind.crowding_distance))
            selected.append(copy.deepcopy(winner))
        
        return selected
    
    def crossover(self, 
                  parent1: Individual,
                  parent2: Individual) -> Tuple[Individual, Individual]:
        """
        Perform crossover between two parents.
        
        Uses Simulated Binary Crossover (SBX) which is widely used in
        real-parameter evolutionary algorithms.
        """
        if self.crossover_type == CrossoverType.SIMULATED_BINARY:
            return self._sbx_crossover(parent1, parent2)
        else:
            return self._sbx_crossover(parent1, parent2)
    
    def _sbx_crossover(self,
                       parent1: Individual,
                       parent2: Individual) -> Tuple[Individual, Individual]:
        """
        Simulated Binary Crossover (SBX).
        
        Reference: Deb & Agrawal, "Simulated Binary Crossover for Continuous
        Search Space", Complex Systems 1995
        """
        if self.rng.random() > self.config.crossover_prob:
            return copy.deepcopy(parent1), copy.deepcopy(parent2)
        
        var_dim = len(parent1.variables)
        
        child1_vars = np.copy(parent1.variables)
        child2_vars = np.copy(parent2.variables)
        
        eta = self.config.crossover_eta
        
        for i in range(var_dim):
            if self.rng.random() < 0.5:
                x1 = parent1.variables[i]
                x2 = parent2.variables[i]
                
                if abs(x1 - x2) > 1e-14:
                    x_low = self.lower_bounds[i] if self.lower_bounds is not None else min(x1, x2) - 1.0
                    x_high = self.upper_bounds[i] if self.upper_bounds is not None else max(x1, x2) + 1.0
                    
                    beta = 1.0 + (2.0 * min(x1 - x_low, x_high - x2)) / abs(x2 - x1)
                    alpha = 2.0 - beta ** -(eta + 1)
                    
                    u = self.rng.random()
                    if u <= 1.0 / alpha:
                        beta_q = (u * alpha) ** (1.0 / (eta + 1))
                    else:
                        beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1))
                    
                    child1_vars[i] = 0.5 * ((x1 + x2) - beta_q * abs(x2 - x1))
                    child2_vars[i] = 0.5 * ((x1 + x2) + beta_q * abs(x2 - x1))
                    
                    if self.lower_bounds is not None and self.upper_bounds is not None:
                        child1_vars[i] = np.clip(child1_vars[i], x_low, x_high)
                        child2_vars[i] = np.clip(child2_vars[i], x_low, x_high)
        
        child1 = Individual(variables=child1_vars)
        child2 = Individual(variables=child2_vars)
        
        return child1, child2
    
    def mutate(self, 
               individual: Individual,
               gradient: Optional[np.ndarray] = None) -> Individual:
        """
        Mutate an individual.
        
        Supports multiple mutation types, including gradient-guided mutation
        for fusion with PINN.
        """
        if self.rng.random() > self.config.mutation_prob:
            return individual
        
        if self.mutation_type == MutationType.GRADIENT_GUIDED and gradient is not None:
            return self._gradient_guided_mutation(individual, gradient)
        else:
            return self._polynomial_mutation(individual)
    
    def _polynomial_mutation(self, individual: Individual) -> Individual:
        """
        Polynomial mutation.
        
        Reference: Deb & Agrawal, "Understanding Interactions among Genetic
        Algorithm Parameters", Foundations of Genetic Algorithms 1999
        """
        eta = self.config.mutation_eta
        var_dim = len(individual.variables)
        
        mutated = copy.deepcopy(individual)
        
        for i in range(var_dim):
            if self.rng.random() < 1.0 / var_dim:
                x = individual.variables[i]
                
                x_low = self.lower_bounds[i] if self.lower_bounds is not None else x - 1.0
                x_high = self.upper_bounds[i] if self.upper_bounds is not None else x + 1.0
                
                delta1 = (x - x_low) / (x_high - x_low + 1e-10)
                delta2 = (x_high - x) / (x_high - x_low + 1e-10)
                
                u = self.rng.random()
                
                if u <= 0.5:
                    delta_q = (2.0 * u + (1.0 - 2.0 * u) * (1.0 - delta1) ** (eta + 1)) ** (1.0 / (eta + 1)) - 1.0
                else:
                    delta_q = 1.0 - (2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (1.0 - delta2) ** (eta + 1)) ** (1.0 / (eta + 1))
                
                mutated.variables[i] = x + delta_q * (x_high - x_low)
                
                if self.lower_bounds is not None and self.upper_bounds is not None:
                    mutated.variables[i] = np.clip(
                        mutated.variables[i],
                        self.lower_bounds[i],
                        self.upper_bounds[i]
                    )
        
        mutated.evaluated = False
        return mutated
    
    def _gradient_guided_mutation(self,
                                   individual: Individual,
                                   gradient: np.ndarray) -> Individual:
        """
        Gradient-guided mutation.
        
        Uses gradient information from PINN to guide mutation direction.
        This is the key innovation in the PINN-NSGA-III fusion.
        """
        mutated = copy.deepcopy(individual)
        
        if gradient is None or len(gradient) != len(individual.variables):
            return self._polynomial_mutation(individual)
        
        step_size = self.config.gradient_weight * (self.upper_bounds - self.lower_bounds)
        
        if self.config.use_gradient_guided:
            noise = self.rng.normal(0, 0.1, size=len(individual.variables))
            
            direction = -gradient / (np.linalg.norm(gradient) + 1e-10)
            
            mutated.variables = individual.variables + step_size * (direction + noise)
            
            if self.lower_bounds is not None and self.upper_bounds is not None:
                mutated.variables = np.clip(
                    mutated.variables,
                    self.lower_bounds,
                    self.upper_bounds
                )
        
        mutated.evaluated = False
        return mutated


class NSGA3Algorithm:
    """
    NSGA-III: Non-dominated Sorting Genetic Algorithm III.
    
    Designed for many-objective optimization problems (3+ objectives).
    
    Key features:
    1. Reference point-based selection
    2. Non-dominated sorting
    3. Crowding distance for diversity
    4. Support for gradient-guided mutation (PINN fusion)
    
    Reference: Deb & Jain, "An Evolutionary Many-Objective Optimization Algorithm
    Using Reference-Point-Based Non-dominated Sorting Approach",
    IEEE Transactions on Evolutionary Computation 2014
    """
    
    def __init__(self,
                 config: NSGA3Config,
                 objective_functions: List[Callable],
                 constraint_functions: Optional[List[Callable]] = None,
                 variable_bounds: Optional[List[Tuple[float, float]]] = None,
                 gradient_callback: Optional[Callable] = None,
                 logger_instance: Optional[logging.Logger] = None):
        
        self.config = config
        self.objective_functions = objective_functions
        self.constraint_functions = constraint_functions or []
        self.gradient_callback = gradient_callback
        self.logger = logger_instance or logger
        
        self.num_objectives = config.num_objectives
        self.num_variables = len(variable_bounds) if variable_bounds else config.num_objectives
        
        if variable_bounds:
            self.lower_bounds = np.array([b[0] for b in variable_bounds])
            self.upper_bounds = np.array([b[1] for b in variable_bounds])
        else:
            self.lower_bounds = np.zeros(self.num_variables)
            self.upper_bounds = np.ones(self.num_variables)
        
        self.operators = NSGA3Operators(config)
        self.operators.set_bounds(self.lower_bounds, self.upper_bounds)
        
        num_ref_divisions = max(4, min(config.num_reference_points // self.num_objectives, 12))
        self.reference_points_coords = ReferencePointGenerator.generate(
            self.num_objectives, num_ref_divisions
        )
        self.reference_points = [
            ReferencePoint(coords, i) 
            for i, coords in enumerate(self.reference_points_coords)
        ]
        
        self.rng = np.random.default_rng(config.random_seed)
        
        self.population: List[Individual] = []
        self.best_pareto_front = ParetoFront()
        
        self.convergence_history: List[Dict[str, float]] = []
        self.diversity_history: List[Dict[str, float]] = []
        
        self.generations_run = 0
        
        self.logger.info(f"NSGA-III initialized")
        self.logger.info(f"  - Population size: {config.population_size}")
        self.logger.info(f"  - Number of objectives: {self.num_objectives}")
        self.logger.info(f"  - Number of variables: {self.num_variables}")
        self.logger.info(f"  - Reference points: {len(self.reference_points)}")
        self.logger.info(f"  - Gradient-guided mutation: {config.use_gradient_guided}")
    
    def initialize_population(self) -> List[Individual]:
        """Initialize random population."""
        population = []
        
        for _ in range(self.config.population_size):
            variables = self.rng.uniform(
                self.lower_bounds,
                self.upper_bounds,
                size=self.num_variables
            )
            individual = Individual(variables=variables.astype(np.float64))
            population.append(individual)
        
        self._evaluate_population(population)
        
        return population
    
    def _evaluate_population(self, population: List[Individual]) -> None:
        """Evaluate all individuals in population."""
        for individual in population:
            if not individual.evaluated:
                self._evaluate_individual(individual)
    
    def _evaluate_individual(self, individual: Individual) -> None:
        """Evaluate a single individual."""
        objectives = []
        for obj_func in self.objective_functions:
            obj_value = obj_func(individual.variables)
            objectives.append(float(obj_value))
        
        individual.objectives = np.array(objectives)
        
        constraint_violations = []
        for const_func in self.constraint_functions:
            const_value = const_func(individual.variables)
            constraint_violations.append(max(0.0, float(const_value)))
        
        individual.constraints = np.array(constraint_violations)
        individual.constraint_violation = float(np.sum(constraint_violations))
        
        if self.gradient_callback is not None and self.config.use_gradient_guided:
            try:
                gradient = self.gradient_callback(individual.variables)
                if gradient is not None:
                    individual.gradient = np.array(gradient).flatten()
            except Exception as e:
                self.logger.debug(f"Gradient computation failed: {e}")
        
        individual.evaluated = True
    
    def _fast_non_dominated_sort(self, population: List[Individual]) -> List[List[Individual]]:
        """
        Fast non-dominated sorting.
        
        Groups individuals into non-dominated fronts.
        """
        population_size = len(population)
        
        n = np.zeros(population_size, dtype=int)
        S: List[List[int]] = [[] for _ in range(population_size)]
        
        fronts: List[List[int]] = [[]]
        
        for p in range(population_size):
            for q in range(population_size):
                if p == q:
                    continue
                
                if self._dominates(population[p], population[q]):
                    S[p].append(q)
                elif self._dominates(population[q], population[p]):
                    n[p] += 1
            
            if n[p] == 0:
                population[p].rank = 0
                fronts[0].append(p)
        
        front_idx = 0
        while fronts[front_idx]:
            next_front: List[int] = []
            
            for p in fronts[front_idx]:
                for q in S[p]:
                    n[q] -= 1
                    if n[q] == 0:
                        population[q].rank = front_idx + 1
                        next_front.append(q)
            
            front_idx += 1
            fronts.append(next_front)
        
        fronts.pop()
        
        individual_fronts: List[List[Individual]] = []
        for front in fronts:
            individual_fronts.append([population[i] for i in front])
        
        return individual_fronts
    
    def _dominates(self, ind1: Individual, ind2: Individual) -> bool:
        """
        Check if ind1 dominates ind2.
        
        A solution x dominates y if:
        1. x is not worse than y in all objectives
        2. x is strictly better than y in at least one objective
        
        Also considers constraint violation: feasible solutions always
        dominate infeasible ones.
        """
        if ind1.constraint_violation > 0 and ind2.constraint_violation == 0:
            return False
        
        if ind1.constraint_violation == 0 and ind2.constraint_violation > 0:
            return True
        
        if ind1.constraint_violation > 0 and ind2.constraint_violation > 0:
            return ind1.constraint_violation < ind2.constraint_violation
        
        better = False
        
        for i in range(self.num_objectives):
            if ind1.objectives[i] > ind2.objectives[i]:
                return False
            if ind1.objectives[i] < ind2.objectives[i]:
                better = True
        
        return better
    
    def _associate_to_reference_points(self, 
                                        individuals: List[Individual],
                                        fronts: List[List[Individual]]):
        """
        Associate individuals to reference points.
        
        This is the core of NSGA-III's selection mechanism.
        """
        for rp in self.reference_points:
            rp.reset()
        
        all_individuals = [ind for front in fronts for ind in front]
        
        if not all_individuals:
            return
        
        objectives = np.array([ind.objectives for ind in all_individuals])
        
        min_obj = np.min(objectives, axis=0)
        max_obj = np.max(objectives, axis=0)
        
        if np.all(max_obj == min_obj):
            normalized = objectives
        else:
            normalized = (objectives - min_obj) / (max_obj - min_obj + 1e-10)
        
        for i, ind in enumerate(all_individuals):
            min_dist = float('inf')
            best_rp_idx = -1
            
            for j, rp in enumerate(self.reference_points):
                rp_coords = rp.coordinates
                
                if np.linalg.norm(rp_coords) == 0:
                    continue
                
                proj = np.dot(normalized[i], rp_coords) / np.linalg.norm(rp_coords)
                proj_point = proj * rp_coords / np.linalg.norm(rp_coords)
                
                dist = np.linalg.norm(normalized[i] - proj_point)
                
                if dist < min_dist:
                    min_dist = dist
                    best_rp_idx = j
            
            if best_rp_idx >= 0:
                ind.reference_point_association = best_rp_idx
                self.reference_points[best_rp_idx].associated_individuals.append(ind)
                
                if min_dist < self.reference_points[best_rp_idx].min_distance:
                    self.reference_points[best_rp_idx].min_distance = min_dist
                    self.reference_points[best_rp_idx].closest_individual = ind
    
    def _select_next_population(self,
                                 parents: List[Individual],
                                 offspring: List[Individual]) -> List[Individual]:
        """
        Select next population using NSGA-III selection mechanism.
        
        Combines parents and offspring, then selects N individuals
        based on non-dominated ranks and reference point association.
        """
        combined = parents + offspring
        
        fronts = self._fast_non_dominated_sort(combined)
        
        next_population: List[Individual] = []
        front_idx = 0
        
        while front_idx < len(fronts) and len(next_population) + len(fronts[front_idx]) <= self.config.population_size:
            for ind in fronts[front_idx]:
                ind.crowding_distance = 0.0
            next_population.extend(fronts[front_idx])
            front_idx += 1
        
        if len(next_population) < self.config.population_size and front_idx < len(fronts):
            last_front = fronts[front_idx]
            
            remaining = self.config.population_size - len(next_population)
            
            self._associate_to_reference_points(
                next_population + last_front,
                [next_population, last_front]
            )
            
            niche_counts = {}
            for rp in self.reference_points:
                in_next = sum(1 for ind in rp.associated_individuals if ind in next_population)
                niche_counts[rp.index] = in_next
            
            available = [ind for ind in last_front if ind.reference_point_association >= 0]
            
            selected_from_last = []
            available_sorted = sorted(
                available,
                key=lambda ind: (
                    niche_counts.get(ind.reference_point_association, 0),
                    -self.reference_points[ind.reference_point_association].min_distance if ind.reference_point_association >= 0 else float('inf')
                )
            )
            
            selected_from_last = available_sorted[:remaining]
            next_population.extend(selected_from_last)
        
        return next_population
    
    def _compute_crowding_distance(self, front: List[Individual]) -> None:
        """Compute crowding distance for diversity preservation."""
        if len(front) <= 2:
            for ind in front:
                ind.crowding_distance = float('inf')
            return
        
        for ind in front:
            ind.crowding_distance = 0.0
        
        for obj_idx in range(self.num_objectives):
            front_sorted = sorted(front, key=lambda ind: ind.objectives[obj_idx])
            
            front_sorted[0].crowding_distance = float('inf')
            front_sorted[-1].crowding_distance = float('inf')
            
            obj_range = front_sorted[-1].objectives[obj_idx] - front_sorted[0].objectives[obj_idx]
            
            if obj_range > 0:
                for i in range(1, len(front_sorted) - 1):
                    front_sorted[i].crowding_distance += (
                        front_sorted[i+1].objectives[obj_idx] - 
                        front_sorted[i-1].objectives[obj_idx]
                    ) / obj_range
    
    def evolve(self,
               max_generations: Optional[int] = None,
               callback: Optional[Callable] = None) -> NSGA3Result:
        """
        Run the NSGA-III optimization.
        
        Args:
            max_generations: Maximum generations (overrides config)
            callback: Optional callback function
            
        Returns:
            NSGA3Result with optimization results
        """
        import time
        
        start_time = time.time()
        generations = max_generations if max_generations else self.config.num_generations
        
        self.logger.info(f"Starting NSGA-III optimization for {generations} generations...")
        
        if not self.population:
            self.population = self.initialize_population()
        
        for gen in range(generations):
            parents = self.operators.select(self.population, len(self.population))
            
            offspring = []
            for i in range(0, len(parents), 2):
                if i + 1 < len(parents):
                    child1, child2 = self.operators.crossover(parents[i], parents[i+1])
                    
                    if self.config.use_gradient_guided and self.gradient_callback:
                        gradient = None
                        try:
                            gradient = self.gradient_callback(child1.variables)
                        except:
                            pass
                        child1 = self.operators.mutate(child1, gradient)
                        
                        try:
                            gradient = self.gradient_callback(child2.variables)
                        except:
                            pass
                        child2 = self.operators.mutate(child2, gradient)
                    else:
                        child1 = self.operators.mutate(child1)
                        child2 = self.operators.mutate(child2)
                    
                    offspring.extend([child1, child2])
            
            self._evaluate_population(offspring)
            
            self.population = self._select_next_population(self.population, offspring)
            
            self._update_pareto_front()
            
            self._record_history(gen)
            
            if (gen + 1) % self.config.logging_interval == 0:
                self._log_generation(gen + 1, generations)
            
            if callback is not None:
                callback(gen, self.population, self.best_pareto_front)
        
        self.generations_run = generations
        training_time = time.time() - start_time
        
        best_individual = None
        if self.best_pareto_front.individuals:
            best_individual = self.best_pareto_front.get_compromise_solution()
        
        result = NSGA3Result(
            pareto_front=self.best_pareto_front,
            final_population=self.population,
            generations=generations,
            training_time=training_time,
            convergence_history=self.convergence_history,
            diversity_history=self.diversity_history,
            best_individual=best_individual,
            metadata={
                "algorithm": "NSGA-III",
                "population_size": self.config.population_size,
                "num_objectives": self.num_objectives,
                "num_variables": self.num_variables,
                "gradient_guided": self.config.use_gradient_guided,
            }
        )
        
        self.logger.info(f"NSGA-III optimization complete in {training_time:.2f} seconds")
        self.logger.info(f"  - Pareto front size: {self.best_pareto_front.size()}")
        self.logger.info(f"  - Best constraint violation: {best_individual.constraint_violation if best_individual else 'N/A'}")
        
        return result
    
    def _update_pareto_front(self) -> None:
        """Update the best Pareto front found."""
        current_front = []
        
        for ind in self.population:
            dominated = False
            
            for other in self.population:
                if ind is other:
                    continue
                
                if self._dominates(other, ind):
                    dominated = True
                    break
            
            if not dominated:
                current_front.append(copy.deepcopy(ind))
        
        combined = self.best_pareto_front.individuals + current_front
        
        non_dominated = []
        for i, ind in enumerate(combined):
            dominated = False
            for j, other in enumerate(combined):
                if i == j:
                    continue
                if self._dominates(other, ind):
                    dominated = True
                    break
            
            if not dominated:
                non_dominated.append(ind)
        
        seen = set()
        unique = []
        for ind in non_dominated:
            key = tuple(round(x, 6) for x in ind.objectives)
            if key not in seen:
                seen.add(key)
                unique.append(ind)
        
        if len(unique) > self.config.pareto_front_size:
            indices = self.rng.choice(len(unique), size=self.config.pareto_front_size, replace=False)
            unique = [unique[i] for i in indices]
        
        self.best_pareto_front = ParetoFront(
            individuals=unique,
            generation=self.generations_run
        )
    
    def _record_history(self, generation: int) -> None:
        """Record convergence and diversity metrics."""
        if not self.best_pareto_front.individuals:
            return
        
        objectives = self.best_pareto_front.get_objectives_matrix()
        
        if len(objectives) > 0:
            mean_objectives = np.mean(objectives, axis=0)
            min_objectives = np.min(objectives, axis=0)
            max_objectives = np.max(objectives, axis=0)
            
            self.convergence_history.append({
                "generation": generation + 1,
                **{f"mean_obj_{i}": mean_objectives[i] for i in range(len(mean_objectives))},
                **{f"min_obj_{i}": min_objectives[i] for i in range(len(min_objectives))},
                **{f"max_obj_{i}": max_objectives[i] for i in range(len(max_objectives))},
            })
            
            hypervolume = self._compute_hypervolume(objectives)
            
            self.diversity_history.append({
                "generation": generation + 1,
                "pareto_size": len(self.best_pareto_front.individuals),
                "hypervolume": hypervolume,
            })
    
    def _compute_hypervolume(self, objectives: np.ndarray) -> float:
        """
        Compute approximate hypervolume indicator.
        
        Reference point is the maximum in each objective.
        """
        if len(objectives) == 0:
            return 0.0
        
        ref_point = np.max(objectives, axis=0) + 1.0
        
        hypervolume = 0.0
        for obj in objectives:
            hypervolume += np.prod(np.maximum(0.0, ref_point - obj))
        
        return hypervolume / len(objectives)
    
    def _log_generation(self, current: int, total: int) -> None:
        """Log generation statistics."""
        if self.best_pareto_front.individuals:
            objectives = self.best_pareto_front.get_objectives_matrix()
            
            log_msg = f"Generation {current}/{total}: "
            log_msg += f"Pareto size={self.best_pareto_front.size()}, "
            
            for i in range(min(self.num_objectives, 3)):
                log_msg += f"Obj{i}=[{np.min(objectives[:, i]):.4f}, {np.max(objectives[:, i]):.4f}] "
            
            self.logger.info(log_msg)
    
    def get_pareto_front(self) -> ParetoFront:
        """Get the current Pareto front."""
        return self.best_pareto_front
    
    def get_population(self) -> List[Individual]:
        """Get the current population."""
        return self.population.copy()
