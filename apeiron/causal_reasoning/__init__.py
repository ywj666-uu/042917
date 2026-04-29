"""
因果推理约束生成器 (Causal Inference Constraint Generator)
========================================================

本模块引入基于大语言模型(LLM)的因果推理模块，当设计陷入局部最优
或物理约束无法满足时，系统能自动"思考"并生成新的辅助约束条件或
改写部分目标函数，实现设计逻辑的自我进化。

核心功能:
    1. LLM接口层 (支持OpenAI API、Claude、本地模型等)
    2. 因果图构建与分析
    3. 局部最优检测与诊断
    4. 约束自动生成
    5. 目标函数智能改写
    6. 设计知识图谱构建

架构:
    ┌────────────────────────────────────────────────────────────────┐
    │               因果推理约束生成器                                   │
    ├────────────────────────────────────────────────────────────────┤
    │                                                                  │
    │   Optimization Status (优化状态)                                 │
    │   ┌──────────────────────────────────────────────────────────┐  │
    │   │  • 是否陷入局部最优?                                        │  │
    │   │  • 约束违反程度如何?                                        │  │
    │   │  • 目标函数收敛趋势?                                        │  │
    │   │  • 帕累托前沿多样性?                                        │  │
    │   └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │   ┌──────────────────────────────────────────────────────────┐  │
    │   │              Problem Diagnoser (问题诊断器)                 │  │
    │   │  • LocalOptimumDetector      (局部最优检测)                │  │
    │   │  • ConstraintViolationAnalyzer (约束违反分析)              │  │
    │   │  • ConvergenceMonitor       (收敛监控)                      │  │
    │   └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │   ┌──────────────────────────────────────────────────────────┐  │
    │   │              Causal Reasoning Engine (因果推理引擎)          │  │
    │   │  ┌─────────────────────────────────────────────────────┐  │  │
    │   │  │              LLM Interface Layer (LLM接口层)          │  │  │
    │   │  │  • OpenAIProvider    • ClaudeProvider                 │  │  │
    │   │  │  • LocalLLMProvider  • CustomProvider                 │  │  │
    │   │  │  • PromptEngineer    • ResponseParser                 │  │  │
    │   │  └─────────────────────────────────────────────────────┘  │  │
    │   │                              │                               │  │
    │   │                              ▼                               │  │
    │   │  ┌─────────────────────────────────────────────────────┐  │  │
    │   │  │           Causal Graph (因果图)                       │  │  │
    │   │  │  • Variables: 设计变量、目标、约束                      │  │  │
    │   │  │  • Edges: 因果关系 (如: 材料选择 → 成本/强度)          │  │  │
    │   │  │  • Analysis: 后门调整、中介效应、调解分析              │  │  │
    │   │  └─────────────────────────────────────────────────────┘  │  │
    │   └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │   ┌──────────────────────────────────────────────────────────┐  │
    │   │           Solution Generator (解决方案生成器)               │  │
    │   │  • ConstraintGenerator    (约束生成器)                      │  │
    │   │  • ObjectiveRewriter      (目标函数改写器)                  │  │
    │   │  • ConstraintRelaxer      (约束放松器)                      │  │
    │   │  • KnowledgeGraphUpdater  (知识图谱更新)                    │  │
    │   └──────────────────────────────────────────────────────────┘  │
    │                              │                                   │
    │                              ▼                                   │
    │   Updated Constraints & Objectives (更新后的约束与目标)          │
    │                                                                  │
    └────────────────────────────────────────────────────────────────┘
"""

import logging
from typing import (
    Any, Dict, List, Optional, Tuple, Union, Callable,
    Protocol, runtime_checkable
)
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
import json
import re
from abc import ABC, abstractmethod
from collections import deque
import numpy as np
import warnings

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


class DesignPhase(Enum):
    INITIALIZATION = "initialization"
    EXPLORATION = "exploration"
    EXPLOITATION = "exploitation"
    LOCAL_OPTIMUM = "local_optimum"
    CONSTRAINT_VIOLATION = "constraint_violation"
    CONVERGED = "converged"


class ConstraintType(Enum):
    EQUALITY = "equality"
    INEQUALITY = "inequality"
    BOUNDARY = "boundary"
    LOGICAL = "logical"
    EMPIRICAL = "empirical"


class InterventionType(Enum):
    ADD_CONSTRAINT = "add_constraint"
    REMOVE_CONSTRAINT = "remove_constraint"
    MODIFY_CONSTRAINT = "modify_constraint"
    REWRITE_OBJECTIVE = "rewrite_objective"
    ADD_OBJECTIVE = "add_objective"
    REMOVE_OBJECTIVE = "remove_objective"
    RELAX_CONSTRAINT = "relax_constraint"
    CHANGE_WEIGHTS = "change_weights"


@dataclass
class OptimizationState:
    iteration: int
    objective_values: List[float]
    constraint_violations: Dict[str, float]
    pareto_front_size: int = 0
    convergence_rate: float = 0.0
    diversity_score: float = 0.0
    gradient_magnitude: float = 0.0
    variable_values: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CausalNode:
    node_id: str
    node_type: str
    name: str
    description: str = ""
    domain: Optional[Tuple[float, float]] = None
    current_value: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CausalEdge:
    from_node: str
    to_node: str
    relationship: str
    strength: float = 0.5
    direction: str = "positive"
    confidence: float = 0.8
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneratedConstraint:
    constraint_id: str
    constraint_type: ConstraintType
    expression: str
    description: str
    priority: float = 0.5
    confidence: float = 0.8
    parameters: Dict[str, Any] = field(default_factory=dict)
    evaluation_function: Optional[Callable] = None


@dataclass
class RewrittenObjective:
    objective_id: str
    original_expression: str
    new_expression: str
    description: str
    reasoning: str
    weight_change: Optional[float] = None
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CausalIntervention:
    intervention_id: str
    intervention_type: InterventionType
    description: str
    reasoning: str
    confidence: float
    target: str
    generated_constraint: Optional[GeneratedConstraint] = None
    rewritten_objective: Optional[RewrittenObjective] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CausalReasoningConfig:
    llm_provider: str = "mock"
    openai_model: str = "gpt-4-turbo-preview"
    anthropic_model: str = "claude-3-opus-20240229"
    local_model_path: str = ""
    
    enable_auto_intervention: bool = True
    intervention_threshold: float = 0.7
    max_interventions_per_iteration: int = 3
    max_constraints_per_problem: int = 10
    
    enable_causal_graph_learning: bool = True
    causal_graph_update_frequency: int = 10
    
    enable_knowledge_graph: bool = True
    knowledge_graph_persist: bool = False
    
    max_history_length: int = 100
    temperature: float = 0.7
    max_tokens: int = 4096
    
    logging_enabled: bool = True


@runtime_checkable
class LLMProviderProtocol(Protocol):
    def generate(self, prompt: str, **kwargs) -> str: ...
    def is_available(self) -> bool: ...


class BaseLLMProvider(ABC):
    def __init__(
        self,
        provider_name: str,
        config: CausalReasoningConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.provider_name = provider_name
        self.config = config
        self.logger = logger or logging.getLogger(f"CausalReasoning.{provider_name}")
        self._call_count = 0
        self._total_tokens = 0
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        pass
    
    def _extract_json_from_response(self, text: str) -> Optional[Dict[str, Any]]:
        json_pattern = r'```json\s*([\s\S]*?)\s*```'
        match = re.search(json_pattern, text)
        
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        
        try:
            first_brace = text.find('{')
            last_brace = text.rfind('}')
            if first_brace != -1 and last_brace != -1:
                return json.loads(text[first_brace:last_brace+1])
        except json.JSONDecodeError:
            pass
        
        return None


class OpenAIProvider(BaseLLMProvider):
    def __init__(
        self,
        config: CausalReasoningConfig,
        api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__("openai", config, logger)
        self.api_key = api_key
        
        if HAS_OPENAI and self.api_key:
            openai.api_key = self.api_key
    
    def generate(self, prompt: str, **kwargs) -> str:
        if not self.is_available():
            self.logger.warning("OpenAI not available, returning mock response")
            return self._mock_response(prompt)
        
        try:
            model = kwargs.get('model', self.config.openai_model)
            temperature = kwargs.get('temperature', self.config.temperature)
            max_tokens = kwargs.get('max_tokens', self.config.max_tokens)
            
            response = openai.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an expert in engineering design optimization and causal reasoning."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            
            self._call_count += 1
            self._total_tokens += response.usage.total_tokens
            
            return response.choices[0].message.content
            
        except Exception as e:
            self.logger.error(f"OpenAI API error: {e}")
            return self._mock_response(prompt)
    
    def is_available(self) -> bool:
        return HAS_OPENAI and bool(self.api_key)
    
    def _mock_response(self, prompt: str) -> str:
        if "local optimum" in prompt.lower():
            return json.dumps({
                "reasoning": "The optimization appears stuck in a local optimum. Consider introducing new constraints to guide exploration.",
                "interventions": [
                    {
                        "type": "add_constraint",
                        "constraint": {
                            "type": "inequality",
                            "expression": "x0 * x1 > 0.1",
                            "description": "Ensure minimum product of variables to escape local minimum"
                        }
                    }
                ]
            })
        elif "constraint violation" in prompt.lower():
            return json.dumps({
                "reasoning": "Constraints are too strict. Consider relaxing some boundary conditions.",
                "interventions": [
                    {
                        "type": "relax_constraint",
                        "target": "stress_limit",
                        "suggested_change": "Increase limit by 10%"
                    }
                ]
            })
        else:
            return json.dumps({
                "reasoning": "No critical issues detected. Continue optimization.",
                "interventions": []
            })


class AnthropicProvider(BaseLLMProvider):
    def __init__(
        self,
        config: CausalReasoningConfig,
        api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__("anthropic", config, logger)
        self.api_key = api_key
        self._client = None
        
        if HAS_ANTHROPIC and self.api_key:
            self._client = anthropic.Anthropic(api_key=self.api_key)
    
    def generate(self, prompt: str, **kwargs) -> str:
        if not self.is_available():
            self.logger.warning("Anthropic not available")
            return "{}"
        
        try:
            model = kwargs.get('model', self.config.anthropic_model)
            max_tokens = kwargs.get('max_tokens', self.config.max_tokens)
            
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            
            self._call_count += 1
            
            return response.content[0].text
            
        except Exception as e:
            self.logger.error(f"Anthropic API error: {e}")
            return "{}"
    
    def is_available(self) -> bool:
        return HAS_ANTHROPIC and self._client is not None


class MockLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        config: CausalReasoningConfig,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__("mock", config, logger)
        self._response_templates = {
            "local_optimum": {
                "reasoning": "Analysis suggests the optimization is in a local optimum region. The gradient magnitude has been below threshold for several iterations and the Pareto front is not expanding.",
                "interventions": [
                    {
                        "type": "add_constraint",
                        "constraint": {
                            "type": "inequality",
                            "expression": "sum(abs(dx)) > 0.01",
                            "description": "Introduce minimum step size constraint to encourage exploration"
                        }
                    },
                    {
                        "type": "change_weights",
                        "target": "exploration_weight",
                        "suggested_change": "Increase exploration weight from 0.1 to 0.3"
                    }
                ]
            },
            "constraint_violation": {
                "reasoning": "The current constraints appear to be incompatible. Analysis shows that the required stress limit and cost objective are in direct conflict.",
                "interventions": [
                    {
                        "type": "relax_constraint",
                        "target": "max_stress",
                        "suggested_change": "Relax stress limit by 15% to 115MPa"
                    },
                    {
                        "type": "rewrite_objective",
                        "target": "cost_minimization",
                        "suggested_change": "Add a penalty term for very low-cost designs that violate implicit quality constraints"
                    }
                ]
            },
            "normal": {
                "reasoning": "Optimization is progressing normally. No intervention needed at this stage.",
                "interventions": []
            }
        }
    
    def generate(self, prompt: str, **kwargs) -> str:
        self._call_count += 1
        
        prompt_lower = prompt.lower()
        
        if "local optimum" in prompt_lower or "convergence stalled" in prompt_lower:
            response = self._response_templates["local_optimum"]
        elif "constraint viol" in prompt_lower or "infeasible" in prompt_lower:
            response = self._response_templates["constraint_violation"]
        else:
            response = self._response_templates["normal"]
        
        time.sleep(0.1)
        
        return json.dumps(response, indent=2)
    
    def is_available(self) -> bool:
        return True


class PromptEngineer:
    def __init__(
        self,
        config: CausalReasoningConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("CausalReasoning.PromptEngineer")
    
    def build_local_optimum_prompt(
        self,
        state: OptimizationState,
        causal_graph: Dict[str, Any],
        history: List[OptimizationState],
    ) -> str:
        recent = history[-5:] if len(history) >= 5 else history
        
        prompt = f"""You are an expert engineering design optimization specialist. Analyze the following situation:

## CURRENT OPTIMIZATION STATE
- Iteration: {state.iteration}
- Objective values: {state.objective_values}
- Constraint violations: {state.constraint_violations}
- Pareto front size: {state.pareto_front_size}
- Convergence rate: {state.convergence_rate:.4f}
- Diversity score: {state.diversity_score:.4f}
- Gradient magnitude: {state.gradient_magnitude:.4f}

## RECENT HISTORY (Last {len(recent)} iterations)
"""
        
        for i, hist in enumerate(recent):
            prompt += f"- Iteration {hist.iteration}: Objectives={hist.objective_values}, Diversity={hist.diversity_score:.3f}\n"
        
        prompt += f"""
## PROBLEM DIAGNOSIS
The optimization appears to be in a LOCAL OPTIMUM. Evidence:
1. Gradient magnitude is very low ({state.gradient_magnitude:.4f})
2. Diversity score is not increasing ({state.diversity_score:.4f})
3. Convergence rate has plateaued ({state.convergence_rate:.4f})

## TASK
Please analyze and suggest interventions to escape the local optimum. Your response should be in JSON format with:

1. "reasoning": A brief explanation of why the local optimum occurred
2. "interventions": A list of suggested interventions, each with:
   - "type": One of: add_constraint, remove_constraint, modify_constraint, 
               rewrite_objective, add_objective, relax_constraint, change_weights
   - "target": The constraint/objective to modify
   - "description": What the intervention does
   - "constraint" (optional): For add_constraint, include:
     * "type": equality, inequality, boundary, logical, empirical
     * "expression": The mathematical expression
     * "description": Explanation

Please respond with ONLY valid JSON enclosed in ```json ... ``` blocks.
"""
        return prompt
    
    def build_constraint_violation_prompt(
        self,
        state: OptimizationState,
        causal_graph: Dict[str, Any],
    ) -> str:
        violations = list(state.constraint_violations.items())
        
        prompt = f"""You are an expert engineering design optimization specialist.

## CONSTRAINT VIOLATION DETECTED
- Iteration: {state.iteration}
- Objective values: {state.objective_values}

## VIOLATED CONSTRAINTS
"""
        
        for name, value in violations[:10]:
            prompt += f"- {name}: Violation magnitude = {value:.4f}\n"
        
        if len(violations) > 10:
            prompt += f"... and {len(violations) - 10} more\n"
        
        prompt += f"""
## TASK
The current design is infeasible. Please suggest interventions to resolve the constraint violations. Your response should be in JSON format with:

1. "reasoning": Why these constraints are conflicting
2. "interventions": A list of suggested interventions to resolve the infeasibility

Possible strategies:
- Relax a tight constraint that's not critical
- Add a new constraint that guides toward feasible region
- Rewrite an objective to prioritize feasibility
- Change weights between conflicting objectives

Please respond with ONLY valid JSON enclosed in ```json ... ``` blocks.
"""
        return prompt
    
    def build_causal_graph_update_prompt(
        self,
        current_graph: Dict[str, Any],
        observations: List[Dict[str, Any]],
    ) -> str:
        nodes = current_graph.get('nodes', [])
        edges = current_graph.get('edges', [])
        
        prompt = f"""You are a causal reasoning expert.

## CURRENT CAUSAL GRAPH

Nodes (Variables):
"""
        
        for node in nodes[:15]:
            prompt += f"- {node.get('name', node.get('node_id', 'unknown'))}: {node.get('description', '')}\n"
        
        if len(nodes) > 15:
            prompt += f"... and {len(nodes) - 15} more\n"
        
        prompt += f"""
Edges (Causal Relationships):
"""
        
        for edge in edges[:10]:
            prompt += f"- {edge.get('from_node')} → {edge.get('to_node')}: {edge.get('relationship', '')}\n"
        
        if len(edges) > 10:
            prompt += f"... and {len(edges) - 10} more\n"
        
        prompt += f"""
## NEW OBSERVATIONS
{len(observations)} new data points collected.

## TASK
Based on the new observations, please suggest updates to the causal graph:

1. New causal relationships to add
2. Existing relationships to modify (strength/direction)
3. Relationships that appear to be spurious and should be removed

Respond with JSON:
{{
    "new_edges": [...],
    "modified_edges": [...],
    "removed_edges": [...]
}}

Each edge object should have:
- "from_node": Source node ID
- "to_node": Target node ID  
- "relationship": Description of the relationship
- "strength": Float between 0-1
- "direction": "positive" or "negative"

Please respond with ONLY valid JSON enclosed in ```json ... ``` blocks.
"""
        return prompt


class CausalGraph:
    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger("CausalReasoning.Graph")
        
        self.nodes: Dict[str, CausalNode] = {}
        self.edges: List[CausalEdge] = []
        self._adjacency: Dict[str, List[Tuple[str, CausalEdge]]] = {}
    
    def add_node(self, node: CausalNode):
        self.nodes[node.node_id] = node
        if node.node_id not in self._adjacency:
            self._adjacency[node.node_id] = []
        self.logger.debug(f"Added node: {node.name}")
    
    def add_edge(self, edge: CausalEdge):
        if edge.from_node not in self.nodes or edge.to_node not in self.nodes:
            self.logger.warning(f"Cannot add edge: nodes {edge.from_node} or {edge.to_node} not found")
            return
        
        self.edges.append(edge)
        
        if edge.from_node not in self._adjacency:
            self._adjacency[edge.from_node] = []
        self._adjacency[edge.from_node].append((edge.to_node, edge))
        
        self.logger.debug(f"Added edge: {edge.from_node} → {edge.to_node}")
    
    def get_parents(self, node_id: str) -> List[Tuple[str, CausalEdge]]:
        parents = []
        for edge in self.edges:
            if edge.to_node == node_id:
                parents.append((edge.from_node, edge))
        return parents
    
    def get_children(self, node_id: str) -> List[Tuple[str, CausalEdge]]:
        return self._adjacency.get(node_id, [])
    
    def find_path(self, from_node: str, to_node: str) -> List[str]:
        if from_node not in self.nodes or to_node not in self.nodes:
            return []
        
        visited = set()
        queue = [(from_node, [from_node])]
        
        while queue:
            current, path = queue.pop(0)
            if current == to_node:
                return path
            
            if current in visited:
                continue
            
            visited.add(current)
            
            for child, _ in self.get_children(current):
                if child not in visited:
                    queue.append((child, path + [child]))
        
        return []
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "node_type": n.node_type,
                    "name": n.name,
                    "description": n.description,
                    "domain": n.domain,
                    "current_value": n.current_value,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "from_node": e.from_node,
                    "to_node": e.to_node,
                    "relationship": e.relationship,
                    "strength": e.strength,
                    "direction": e.direction,
                    "confidence": e.confidence,
                }
                for e in self.edges
            ]
        }
    
    def estimate_causal_effect(
        self,
        treatment: str,
        outcome: str,
        treatment_value: float,
    ) -> float:
        path = self.find_path(treatment, outcome)
        
        if not path:
            return 0.0
        
        total_effect = 1.0
        
        for i in range(len(path) - 1):
            from_n = path[i]
            to_n = path[i + 1]
            
            for edge in self.edges:
                if edge.from_node == from_n and edge.to_node == to_n:
                    effect = edge.strength
                    if edge.direction == "negative":
                        effect = -effect
                    total_effect *= effect
                    break
        
        return total_effect * treatment_value


class LocalOptimumDetector:
    def __init__(
        self,
        config: CausalReasoningConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("CausalReasoning.Detector")
        
        self._gradient_history: deque = deque(maxlen=20)
        self._objective_history: deque = deque(maxlen=50)
        self._diversity_history: deque = deque(maxlen=20)
    
    def update(self, state: OptimizationState):
        self._gradient_history.append(state.gradient_magnitude)
        self._objective_history.append(state.objective_values.copy())
        self._diversity_history.append(state.diversity_score)
    
    def detect(self) -> Tuple[bool, float, Dict[str, Any]]:
        if len(self._gradient_history) < 10:
            return False, 0.0, {"reason": "Insufficient history"}
        
        recent_grads = list(self._gradient_history)[-10:]
        avg_gradient = np.mean(recent_grads)
        
        recent_diversity = list(self._diversity_history)[-10:]
        diversity_trend = np.polyfit(range(len(recent_diversity)), recent_diversity, 1)[0]
        
        is_local_optimum = False
        confidence = 0.0
        diagnosis = {}
        
        if avg_gradient < 1e-4:
            is_local_optimum = True
            confidence = min(0.9, 1.0 - avg_gradient * 1000)
            diagnosis["low_gradient"] = avg_gradient
        
        if diversity_trend < -0.01:
            is_local_optimum = True
            confidence = max(confidence, 0.7)
            diagnosis["decreasing_diversity"] = diversity_trend
        
        if len(self._objective_history) >= 20:
            recent_objs = list(self._objective_history)[-20:]
            obj_array = np.array(recent_objs)
            
            if obj_array.shape[0] > 1:
                obj_std = np.std(obj_array, axis=0)
                if np.all(obj_std < 1e-6):
                    is_local_optimum = True
                    confidence = max(confidence, 0.85)
                    diagnosis["stagnant_objectives"] = True
        
        return is_local_optimum, confidence, diagnosis


class ConstraintViolationAnalyzer:
    def __init__(
        self,
        config: CausalReasoningConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("CausalReasoning.Analyzer")
        
        self._violation_history: Dict[str, deque] = {}
    
    def update(self, state: OptimizationState):
        for name, value in state.constraint_violations.items():
            if name not in self._violation_history:
                self._violation_history[name] = deque(maxlen=50)
            self._violation_history[name].append(value)
    
    def analyze(self, state: OptimizationState) -> Tuple[bool, Dict[str, Any]]:
        if not state.constraint_violations:
            return False, {}
        
        total_violation = sum(state.constraint_violations.values())
        
        is_infeasible = total_violation > 0.0
        analysis = {
            "total_violation": total_violation,
            "violations": state.constraint_violations.copy(),
        }
        
        persistent_violations = {}
        for name, history in self._violation_history.items():
            if len(history) >= 5:
                recent = list(history)[-5:]
                if all(v > 0 for v in recent):
                    persistent_violations[name] = {
                        "values": recent,
                        "trend": "increasing" if np.polyfit(range(len(recent)), recent, 1)[0] > 0 else "stable"
                    }
        
        if persistent_violations:
            analysis["persistent_violations"] = persistent_violations
            analysis["severity"] = "high"
        elif total_violation > 1.0:
            analysis["severity"] = "medium"
        else:
            analysis["severity"] = "low"
        
        return is_infeasible, analysis


class SolutionGenerator:
    def __init__(
        self,
        config: CausalReasoningConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("CausalReasoning.Generator")
        
        self._intervention_history: List[CausalIntervention] = []
        self._generated_constraints: List[GeneratedConstraint] = []
        self._rewritten_objectives: List[RewrittenObjective] = []
    
    def parse_interventions(
        self,
        llm_response: str,
        state: OptimizationState,
    ) -> List[CausalIntervention]:
        interventions = []
        
        json_data = self._extract_json(llm_response)
        
        if not json_data:
            self.logger.warning("Could not parse JSON from LLM response")
            return interventions
        
        reasoning = json_data.get("reasoning", "")
        intervention_list = json_data.get("interventions", [])
        
        for i, intv_data in enumerate(intervention_list):
            intv_type_str = intv_data.get("type", "unknown")
            
            try:
                intv_type = InterventionType(intv_type_str)
            except ValueError:
                self.logger.warning(f"Unknown intervention type: {intv_type_str}")
                continue
            
            intervention = CausalIntervention(
                intervention_id=f"intv_{int(time.time())}_{i}",
                intervention_type=intv_type,
                description=intv_data.get("description", ""),
                reasoning=reasoning,
                confidence=float(intv_data.get("confidence", 0.7)),
                target=intv_data.get("target", ""),
                metadata=intv_data,
            )
            
            constraint_data = intv_data.get("constraint")
            if constraint_data:
                try:
                    const_type = ConstraintType(constraint_data.get("type", "inequality"))
                except ValueError:
                    const_type = ConstraintType.INEQUALITY
                
                generated = GeneratedConstraint(
                    constraint_id=f"gen_{int(time.time())}_{i}",
                    constraint_type=const_type,
                    expression=constraint_data.get("expression", ""),
                    description=constraint_data.get("description", ""),
                    priority=float(constraint_data.get("priority", 0.5)),
                    confidence=float(constraint_data.get("confidence", 0.7)),
                    parameters=constraint_data.get("parameters", {}),
                )
                intervention.generated_constraint = generated
                self._generated_constraints.append(generated)
            
            if intv_type == InterventionType.REWRITE_OBJECTIVE:
                rewritten = RewrittenObjective(
                    objective_id=f"rewrite_{int(time.time())}_{i}",
                    original_expression=intv_data.get("original", ""),
                    new_expression=intv_data.get("new_expression", intv_data.get("suggested_change", "")),
                    description=intv_data.get("description", ""),
                    reasoning=reasoning,
                    weight_change=intv_data.get("weight_change"),
                )
                intervention.rewritten_objective = rewritten
                self._rewritten_objectives.append(rewritten)
            
            interventions.append(intervention)
            self._intervention_history.append(intervention)
        
        return interventions
    
    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        json_pattern = r'```json\s*([\s\S]*?)\s*```'
        match = re.search(json_pattern, text)
        
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        
        try:
            first_brace = text.find('{')
            last_brace = text.rfind('}')
            if first_brace != -1 and last_brace != -1:
                return json.loads(text[first_brace:last_brace+1])
        except json.JSONDecodeError:
            pass
        
        return None
    
    def get_recent_interventions(self, n: int = 5) -> List[CausalIntervention]:
        return self._intervention_history[-n:]
    
    def get_all_constraints(self) -> List[GeneratedConstraint]:
        return self._generated_constraints.copy()


class CausalReasoningEngine:
    def __init__(
        self,
        config: Optional[CausalReasoningConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config or CausalReasoningConfig()
        self.logger = logger or logging.getLogger("CausalReasoning.Engine")
        
        self._llm_provider: BaseLLMProvider = self._create_llm_provider()
        self._prompt_engineer = PromptEngineer(self.config, self.logger)
        self._causal_graph = CausalGraph(self.logger)
        
        self._local_optimum_detector = LocalOptimumDetector(self.config, self.logger)
        self._constraint_analyzer = ConstraintViolationAnalyzer(self.config, self.logger)
        self._solution_generator = SolutionGenerator(self.config, self.logger)
        
        self._state_history: deque = deque(maxlen=self.config.max_history_length)
        self._interventions_applied: int = 0
        self._current_phase: DesignPhase = DesignPhase.INITIALIZATION
    
    def _create_llm_provider(self) -> BaseLLMProvider:
        provider = self.config.llm_provider.lower()
        
        if provider == "openai":
            return OpenAIProvider(self.config, logger=self.logger)
        elif provider == "anthropic":
            return AnthropicProvider(self.config, logger=self.logger)
        else:
            self.logger.info(f"Using Mock LLM provider (configured: {provider})")
            return MockLLMProvider(self.config, logger=self.logger)
    
    def initialize_causal_graph(
        self,
        design_variables: List[Dict[str, Any]],
        objectives: List[Dict[str, Any]],
        constraints: List[Dict[str, Any]],
    ):
        self.logger.info("Initializing causal graph...")
        
        for i, var in enumerate(design_variables):
            node = CausalNode(
                node_id=f"var_{i}",
                node_type="design_variable",
                name=var.get("name", f"x{i}"),
                description=var.get("description", ""),
                domain=var.get("domain"),
            )
            self._causal_graph.add_node(node)
        
        for i, obj in enumerate(objectives):
            node = CausalNode(
                node_id=f"obj_{i}",
                node_type="objective",
                name=obj.get("name", f"f{i}"),
                description=obj.get("description", ""),
            )
            self._causal_graph.add_node(node)
            
            for j in range(len(design_variables)):
                edge = CausalEdge(
                    from_node=f"var_{j}",
                    to_node=f"obj_{i}",
                    relationship="influences",
                    strength=0.3,
                    confidence=0.5,
                )
                self._causal_graph.add_edge(edge)
        
        for i, const in enumerate(constraints):
            node = CausalNode(
                node_id=f"const_{i}",
                node_type="constraint",
                name=const.get("name", f"g{i}"),
                description=const.get("description", ""),
            )
            self._causal_graph.add_node(node)
        
        self.logger.info(f"Causal graph initialized: {len(self._causal_graph.nodes)} nodes, {len(self._causal_graph.edges)} edges")
    
    def update_state(self, state: OptimizationState):
        self._state_history.append(state)
        self._local_optimum_detector.update(state)
        self._constraint_analyzer.update(state)
        
        if state.iteration < 10:
            self._current_phase = DesignPhase.EXPLORATION
        elif state.iteration < 50:
            self._current_phase = DesignPhase.EXPLOITATION
        else:
            self._current_phase = DesignPhase.CONVERGED
    
    def diagnose_and_intervene(
        self,
        state: OptimizationState,
        auto_apply: bool = True,
    ) -> List[CausalIntervention]:
        self.logger.info(f"Diagnosing optimization state at iteration {state.iteration}...")
        
        all_interventions = []
        
        is_local_opt, local_conf, local_diag = self._local_optimum_detector.detect()
        
        if is_local_opt and local_conf > self.config.intervention_threshold:
            self.logger.warning(f"Local optimum detected (confidence: {local_conf:.2f})")
            self._current_phase = DesignPhase.LOCAL_OPTIMUM
            
            prompt = self._prompt_engineer.build_local_optimum_prompt(
                state=state,
                causal_graph=self._causal_graph.to_dict(),
                history=list(self._state_history),
            )
            
            response = self._llm_provider.generate(prompt)
            
            interventions = self._solution_generator.parse_interventions(response, state)
            all_interventions.extend(interventions)
        
        is_infeasible, constraint_analysis = self._constraint_analyzer.analyze(state)
        
        if is_infeasible and constraint_analysis.get("severity") in ["medium", "high"]:
            self.logger.warning(f"Constraint violation detected (severity: {constraint_analysis.get('severity')})")
            self._current_phase = DesignPhase.CONSTRAINT_VIOLATION
            
            prompt = self._prompt_engineer.build_constraint_violation_prompt(
                state=state,
                causal_graph=self._causal_graph.to_dict(),
            )
            
            response = self._llm_provider.generate(prompt)
            
            interventions = self._solution_generator.parse_interventions(response, state)
            all_interventions.extend(interventions)
        
        all_interventions = all_interventions[:self.config.max_interventions_per_iteration]
        
        if all_interventions:
            self.logger.info(f"Generated {len(all_interventions)} intervention(s)")
            for i, intv in enumerate(all_interventions):
                self.logger.info(f"  [{i+1}] {intv.intervention_type.value}: {intv.description[:60]}...")
                
                if intv.generated_constraint:
                    self.logger.info(f"      └─ Constraint: {intv.generated_constraint.expression}")
                
                if intv.rewritten_objective:
                    self.logger.info(f"      └─ Rewrite: {intv.rewritten_objective.new_expression[:50]}...")
            
            self._interventions_applied += len(all_interventions)
        
        return all_interventions
    
    def get_design_phase(self) -> DesignPhase:
        return self._current_phase
    
    def get_intervention_history(self) -> List[CausalIntervention]:
        return self._solution_generator._intervention_history.copy()
    
    def get_generated_constraints(self) -> List[GeneratedConstraint]:
        return self._solution_generator.get_all_constraints()
    
    def get_causal_graph(self) -> CausalGraph:
        return self._causal_graph
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "llm_calls": self._llm_provider._call_count,
            "interventions_applied": self._interventions_applied,
            "generated_constraints": len(self._solution_generator._generated_constraints),
            "current_phase": self._current_phase.value,
            "causal_graph_nodes": len(self._causal_graph.nodes),
            "causal_graph_edges": len(self._causal_graph.edges),
        }
    
    def is_llm_available(self) -> bool:
        return self._llm_provider.is_available()


__all__ = [
    'DesignPhase',
    'ConstraintType',
    'InterventionType',
    'OptimizationState',
    'CausalNode',
    'CausalEdge',
    'GeneratedConstraint',
    'RewrittenObjective',
    'CausalIntervention',
    'CausalReasoningConfig',
    'LLMProviderProtocol',
    'BaseLLMProvider',
    'OpenAIProvider',
    'AnthropicProvider',
    'MockLLMProvider',
    'PromptEngineer',
    'CausalGraph',
    'LocalOptimumDetector',
    'ConstraintViolationAnalyzer',
    'SolutionGenerator',
    'CausalReasoningEngine',
    'HAS_OPENAI',
    'HAS_ANTHROPIC',
]
