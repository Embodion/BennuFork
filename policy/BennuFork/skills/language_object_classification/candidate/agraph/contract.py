"""Shared graph/node contract for the ASPIRE graph DLC pilot (main-owned, frozen per candidate)."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Protocol

from .diagnostics import digest

PASS, FAIL, UNKNOWN = 'PASS', 'FAIL', 'UNKNOWN'
STATUSES = (PASS, FAIL, UNKNOWN)
DONE = '__done__'
ABORT = '__abort__'


class BudgetExhausted(RuntimeError):
    pass


class EvidenceUnavailable(RuntimeError):
    """Required evidence could not be obtained (perception, generic model or semantic call).
    Never means observed absence. The executor maps it to UNKNOWN if a node does not."""


class TargetNotObserved(EvidenceUnavailable):
    """Perception could not identify the queried object/region in a fresh frame."""


@dataclass
class NodeResult:
    status: str
    cause: str | None = None
    evidence: dict = field(default_factory=dict)
    actions: int = 0
    progress: bool = False
    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f'invalid status {self.status}')


@dataclass
class Observed:
    """One language-grounded object/region estimate from a single fresh RGB-D frame."""
    query: str
    label: str
    frame: int
    rgb_sha256: str
    box_xyxy: list
    mask_pixels: int
    sam_score: float
    cloud: Any
    geometry: dict
    attributes: dict = field(default_factory=dict)

    @property
    def center(self):
        return list(self.geometry['center'])

    @property
    def top_z(self):
        return float(self.geometry['top_z'])


class Perception(Protocol):
    def ground(self, query: str, stage: str, held: bool | None = None) -> Observed:
        pass

    def ground_all(self, query: str, stage: str, held: bool | None = None) -> list[Observed]:
        """All visible instances matching query in ONE fresh frame."""

    def last_frame(self) -> dict:
        """{'frame','rgb_path','rgb_sha256','K','T_world_camera'} of the latest capture."""


class Skills(Protocol):
    """Arm-level skills. arm in ctx.robot.arms ('left'/'right'); None lets the skill choose.
    Every skill returns NodeResult with evidence['arm'] and consumed native actions."""
    def pick(self, obj: Observed, arm: str | None = None) -> NodeResult: ...
    def transport(self, arm: str, target_xyz, clearance: float = .10) -> NodeResult: ...
    def place(self, arm: str, target_xyz, release: bool = True, drop_height: float = .03) -> NodeResult: ...
    def push(self, arm: str, start_xyz, end_xyz, contact_height: float = .02) -> NodeResult: ...
    def handover(self, src_arm: str, dst_arm: str, obj: Observed | None = None) -> NodeResult: ...
    def release(self, arm: str) -> NodeResult: ...
    def retreat(self, arm: str, height: float = .12) -> NodeResult: ...
    def home(self, arm: str | None = None) -> NodeResult: ...
    def verify_held(self, arm: str, query: str) -> NodeResult: ...
    def reachable(self, arm: str, xyz) -> bool: ...


class Agent(Protocol):
    def ask(self, purpose: str, prompt: str, images: list = (), schema: dict | None = None) -> dict:
        pass


class Robot(Protocol):
    arms: dict
    def tcp(self, arm: str): ...
    def base_transform(self, arm: str): ...
    @property
    def action_count(self) -> int: ...
    @property
    def action_limit(self) -> int: ...


@dataclass
class TaskContext:
    instruction: str
    perception: Perception
    skills: Skills
    agent: Agent
    robot: Robot
    params: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    log: Callable[..., None] = lambda event, **kw: None

    def remaining_actions(self) -> int:
        return int(self.robot.action_limit) - int(self.robot.action_count)


@dataclass
class Node:
    """A graph node. ``requires`` lists ctx.facts keys a predecessor must have written as
    evidence (missing -> UNKNOWN 'missing_predecessor_evidence', node not entered).
    ``ready`` checks further entry conditions from ctx.facts/fresh evidence;
    ``run`` executes and verifies its own postcondition."""
    name: str
    run: Callable[[TaskContext], NodeResult]
    ready: Callable[[TaskContext], str] = lambda ctx: PASS
    postcondition: str = ''
    requires: tuple = ()


@dataclass
class Graph:
    task: str
    nodes: dict
    start: str
    edges: dict
    max_stagnant_visits: int = 4
    max_transitions: int | None = 400
    description: str = ''
    unlimited: bool = False

    def validate(self):
        if self.start not in self.nodes:
            raise ValueError('start node missing')
        if self.max_transitions is None and not self.unlimited:
            raise ValueError('max_transitions=None requires an explicit unlimited graph')
        if self.max_stagnant_visits < 1 or (self.max_transitions is not None and self.max_transitions < 1):
            raise ValueError('loop bounds must be positive')
        for name, out in self.edges.items():
            if name not in self.nodes:
                raise ValueError(f'edge from unknown node {name}')
            for status, target in out.items():
                if status not in STATUSES:
                    raise ValueError(f'bad status {status} on {name}')
                if target not in self.nodes and target not in (DONE, ABORT):
                    raise ValueError(f'edge {name}->{target} unknown')
        missing = [n for n in self.nodes if n not in self.edges]
        if missing:
            raise ValueError(f'nodes without edges: {missing}')
        return self


def loop_bounds(params, search_kinds=()):
    """Graph loop-bound kwargs (max_stagnant_visits, max_transitions, unlimited) from task params."""
    from .search_budget import UNLIMITED, validate_config
    unlimited = validate_config(params.get('search'), search_kinds) == UNLIMITED
    mt = params['max_transitions']
    if mt is None and not unlimited:
        raise ValueError('max_transitions null requires every search row to be explicit mode="unlimited"')
    return dict(max_stagnant_visits=int(params['max_stagnant_visits']),
                max_transitions=None if mt is None else int(mt), unlimited=unlimited)


class GraphExecutor:

    def __init__(self, graph: Graph):
        self.graph = graph.validate()
        self.trace = []

    def run(self, ctx: TaskContext) -> dict:
        name, visits, stagnant, previous = self.graph.start, {}, {}, None
        terminal, transitions = None, 0
        while True:
            if name in (DONE, ABORT):
                terminal = name
                break
            transitions += 1
            visits[name] = visits.get(name, 0) + 1
            stagnant[name] = stagnant.get(name, 0) + 1
            row = dict(node=name, visit=visits[name], stagnant_visit=stagnant[name], reached=True,
                       entered=False, postcondition_pass=None, handoff_pass=None, status=None, cause=None)
            if previous is not None and previous['status'] == PASS:
                previous_row = previous
            else:
                previous_row = None
            if stagnant[name] > self.graph.max_stagnant_visits or (
                    self.graph.max_transitions is not None and transitions > self.graph.max_transitions):
                cause = 'max_stagnant_visits' if stagnant[name] > self.graph.max_stagnant_visits else 'max_transitions'
                row.update(status=FAIL, cause=cause)
                self.trace.append(row)
                terminal = ABORT
                break
            if ctx.remaining_actions() <= 0:
                row.update(status=UNKNOWN, cause='native_budget_exhausted')
                self.trace.append(row)
                terminal = 'budget'
                break
            node = self.graph.nodes[name]
            missing = [k for k in node.requires if k not in ctx.facts]
            try:
                gate = UNKNOWN if missing else node.ready(ctx)
            except EvidenceUnavailable as exc:
                gate, row['evidence_error'] = UNKNOWN, f'{type(exc).__name__}: {exc}'
            if previous_row is not None:
                previous_row['handoff_pass'] = gate == PASS
            before, t0 = int(ctx.robot.action_count), time.monotonic()
            if gate != PASS:
                cause = 'missing_predecessor_evidence' if missing else 'entry_condition_' + str(gate)
                row.update(status=gate if gate in STATUSES else UNKNOWN, cause=cause)
                if missing:
                    row['missing_facts'] = missing
                result = NodeResult(row['status'], row['cause'])
            else:
                row['entered'] = True
                try:
                    result = node.run(ctx)
                except BudgetExhausted:
                    row.update(status=UNKNOWN, cause='native_budget_exhausted',
                               actions=int(ctx.robot.action_count) - before,
                               elapsed_s=round(time.monotonic() - t0, 3))
                    self.trace.append(row)
                    ctx.log('node', **row)
                    terminal = 'budget'
                    break
                except EvidenceUnavailable as exc:
                    result = NodeResult(UNKNOWN, 'evidence_unavailable:' + type(exc).__name__, dict(error=str(exc)))
                row.update(status=result.status, cause=result.cause, evidence=result.evidence,
                           postcondition_pass=result.status == PASS)
            row['actions'] = int(ctx.robot.action_count) - before
            row['elapsed_s'] = round(time.monotonic() - t0, 3)
            self.trace.append(row)
            logged = {k: v for k, v in row.items() if k != 'evidence'}
            if row.get('evidence'):
                logged['diag'] = digest(row['evidence'])
            ctx.log('node', **logged)
            if name in ('plan_route', 'ensure_reach', 'recover'):
                kin = getattr(ctx.skills, 'kin', None)
                if kin is not None and hasattr(kin, 'diagnostics'):
                    ctx.log('planning_compute', node=name, **kin.diagnostics())
            if result.status == PASS:
                stagnant[name] = 0
            elif self.graph.unlimited and result.progress:
                stagnant[name] = 0
                row['progress'] = True
            previous = row
            name = self.graph.edges[name].get(result.status, ABORT)
        return dict(task=self.graph.task, terminal=terminal, trace=self.trace, transitions=transitions,
                    loop_bounds=dict(max_stagnant_visits=self.graph.max_stagnant_visits,
                                     max_transitions=self.graph.max_transitions,
                                     mode='unlimited' if self.graph.unlimited else 'bounded'),
                    controller_claims_success=None)
