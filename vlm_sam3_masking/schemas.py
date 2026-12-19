"""Pydantic output models for VLM modules."""

from enum import Enum

from pydantic import BaseModel, Field, PrivateAttr, model_validator


# ============================================================
# Boot Chain 2: Object Discovery
# ============================================================


class ObjectPart(BaseModel):
    """A functionally relevant part of an object, linked to robot actions."""

    part: str = Field(..., description="Part name")
    actions: list[str] = Field(..., description="Robot actions this part is relevant for")


class ObjectParts(BaseModel):
    """Boot Chain 2.5 output: parts for a single object."""

    parts: list[ObjectPart] = Field(
        default_factory=list,
        description="Functional parts linked to actions. Empty if none.",
    )


class DiscoveredObject(BaseModel):
    """An object in the scene with its functional parts."""

    name: str = Field(..., description="Object name")
    count: int = Field(default=1, description="Number of identical objects in the scene")
    hidden: bool = Field(default=False, description="True if object is not currently visible (inside drawer, under cover)")
    parts: list[ObjectPart] = Field(
        default_factory=list,
        description="Functional parts linked to actions. Empty if none.",
    )


class SceneObjects(BaseModel):
    """List of discovered objects with their parts."""

    objects: list[DiscoveredObject] = Field(
        ..., description="List of objects relevant to the task"
    )

    @property
    def names(self) -> list[str]:
        return [obj.name for obj in self.objects]

    @property
    def visible_names(self) -> list[str]:
        return [obj.name for obj in self.objects if not obj.hidden]

    @property
    def hidden_names(self) -> list[str]:
        return [obj.name for obj in self.objects if obj.hidden]

    def get_all_names_with_parts(self) -> list[str]:
        """Object + part 이름 전체 리스트 (e.g., ['mug', 'mug handle', 'cube'])."""
        result = []
        for obj in self.objects:
            result.append(obj.name)
            for p in obj.parts:
                result.append(f"{obj.name} {p.part}")
        return result


# ============================================================
# Phase Chain 2: SAM3 Query (per-object detection config)
# ============================================================


class DetectionQuery(BaseModel):
    """SAM3 detection query for one object."""

    name: str = Field(
        ..., description="Object name (must match discovered object name)"
    )
    query: list[str] = Field(
        ..., description="2-3 text queries for detection"
    )


# ============================================================
# Runtime: Object Registry (Boot Chain 2 + Phase Chain 2 결과 통합, VLM schema 아님)
# ============================================================


class ObjectInstance:
    """Runtime object — discovery name + detection query."""

    def __init__(self, name: str, query: list[str] | None = None):
        self.name = name
        self.query = query

    @property
    def detection_ready(self) -> bool:
        return self.query is not None

    def __repr__(self) -> str:
        return f"ObjectInstance(name={self.name!r}, query={self.query})"


class ObjectRegistry:
    """Boot Chain 2 + Phase Chain 2 결과를 합쳐서 관리하는 runtime registry."""

    def __init__(self, scene: SceneObjects):
        self._objects: dict[str, ObjectInstance] = {}
        self._hidden: set[str] = set()
        for obj in scene.objects:
            self._objects[obj.name] = ObjectInstance(name=obj.name)
            if obj.hidden:
                self._hidden.add(obj.name)
            for p in obj.parts:
                full_name = f"{obj.name} {p.part}"
                self._objects[full_name] = ObjectInstance(name=full_name)

    def is_hidden(self, name: str) -> bool:
        return name in self._hidden

    @property
    def visible_names(self) -> list[str]:
        return [n for n in self._objects if n not in self._hidden]

    @property
    def names(self) -> list[str]:
        return list(self._objects.keys())

    def get(self, name: str) -> ObjectInstance | None:
        return self._objects.get(name)

    def enrich(self, detection: DetectionQuery) -> None:
        obj = self._objects.get(detection.name)
        if obj:
            obj.query = detection.query

    @property
    def all_detection_ready(self) -> bool:
        return all(obj.detection_ready for obj in self._objects.values())

    @property
    def objects(self) -> list[ObjectInstance]:
        return list(self._objects.values())


# ============================================================
# Phase Chain 1: Step Planning — action vocabulary + flat step list
# ============================================================


class ActionVerb(str, Enum):
    """Available action verbs (single arm)."""

    MOVE_TO = "move_to"
    PICK = "pick"
    PLACE = "place"
    # PUSH = "push"
    # PULL = "pull"
    # ROTATE = "rotate"
    UNSTACK = "unstack"
    SCAN = "scan"


# Verb descriptions — schema와 prompt 양쪽에서 사용
ACTION_VERB_DEFS: dict[str, dict[str, str]] = {
    "move_to": {
        "signature": "move_to(object)",
        "description": "Navigate to the target",
        "detail": "The ONLY verb that changes gripper position.",
    },
    "pick": {
        "signature": "pick(object, from position?)",
        "description": "Grasp and lift the object",
        "detail": "position: gripper approach face [top|front].",
    },
    "place": {
        "signature": "place(object, relation, reference)",
        "description": "Release the held object relative to a reference",
        "detail": "relation: on|into|left|right|front.",
    },
    # "push": {
    #     "signature": "push(object)",
    #     "description": "Apply force to move the object without grasping",
    #     "detail": "Push, press, or close depending on the object.",
    # },
    # "pull": {
    #     "signature": "pull(object)",
    #     "description": "Pull or open the object",
    #     "detail": "Pull, open, or draw depending on the object.",
    # },
    # "rotate": {
    #     "signature": "rotate(object, rotation?, goal_state?)",
    #     "description": "Change orientation of the object",
    #     "detail": "rotation: clockwise|counterclockwise.",
    # },
    "unstack": {
        "signature": "unstack(object)",
        "description": "Remove an object that is on top of or inside another and place it nearby",
        "detail": "Placement location is determined at runtime.",
    },
    "scan": {
        "signature": "scan(object)",
        "description": "Look for a hidden or not-yet-visible object using the current camera view",
        "detail": "Triggers SAM3 detection at runtime. Use after revealing the object (opening drawer, removing cover).",
    },
}


def get_verb_definitions() -> str:
    """Phase Chain 1 prompt용 — description + goal fields만 (modifier 제외)."""
    lines = []
    for verb, v in ACTION_VERB_DEFS.items():
        if verb == "move_to":
            lines.append(f"- move_to(object) — {v['description']}. {v['detail']}")
        elif verb == "place":
            lines.append(f"- place(object, relation, reference) — {v['description']}. {v['detail']}")
        else:
            lines.append(f"- {verb}(object) — {v['description']}.")
    return "\n".join(lines)


def get_verb_definitions_full() -> str:
    """Phase Chain 2 modifier prompt용 — signature + description + detail (modifier 포함)."""
    return "\n".join(
        f"- {v['signature']} — {v['description']}. {v['detail']}"
        for v in ACTION_VERB_DEFS.values()
    )


def get_verb_short_descriptions() -> str:
    """Boot Chain 2 prompt용 — verb: short description (part 식별 가이드)."""
    return "\n".join(
        f"  - {verb}: {v['description']}"
        for verb, v in ACTION_VERB_DEFS.items()
        if verb != "move_to"
    )


# --- Modifier Classes ---


class PickModifier(str, Enum):
    """Gripper approach direction for pick."""

    TOP = "top"
    FRONT = "front"


class PlaceModifier(str, Enum):
    """Relation for place — runtime에서 확인/수정."""

    INTO = "into"
    ON = "on"
    LEFT = "left"
    RIGHT = "right"
    FRONT = "front"


class UnstackModifier(str, Enum):
    """Direction to place unstacked object."""

    LEFT = "left"
    RIGHT = "right"
    FRONT = "front"


class PickDecision(BaseModel):
    """Runtime pick modifier decision."""

    position: PickModifier


class PlaceDecision(BaseModel):
    """Runtime place relation decision."""

    relation: PlaceModifier


class UnstackDecision(BaseModel):
    """Runtime unstack placement decision."""

    direction: UnstackModifier


class DepthModifier(str, Enum):
    """Object height level — deep for low objects (on table/ground), shallow for elevated objects."""

    DEEP = "deep"
    SHALLOW = "shallow"


class DepthDecision(BaseModel):
    """Runtime depth modifier decision."""

    depth: DepthModifier



# PlaceRelation = PlaceModifier (동일)
PlaceRelation = PlaceModifier


# --- Action Step (single arm) ---


class ActionStep(BaseModel):
    """A single action step — planning fields only (modifiers added at runtime)."""

    verb: ActionVerb = Field(..., description="Action verb")
    object: str = Field(..., description="Target object name")
    _runtime_instruction: str | None = PrivateAttr(default=None)
    reference: str | None = Field(
        None, description="Reference object for place",
    )
    relation: PlaceRelation | None = Field(
        None, description="Relation to reference for place",
    )
    goal_state: str | None = Field(
        None, description="Target state for rotate",
    )

    @model_validator(mode="after")
    def check_verb_compatibility(self) -> "ActionStep":
        v = self.verb
        if self.relation and v != ActionVerb.PLACE:
            raise ValueError(f"relation is only for place, not {v.value}")
        if v == ActionVerb.PLACE and not self.relation:
            raise ValueError("place requires relation")
        if v == ActionVerb.PLACE and not self.reference:
            raise ValueError("place requires reference object")
        # if self.goal_state and v != ActionVerb.ROTATE:
        #     raise ValueError(f"goal_state is only for rotate, not {v.value}")
        return self

    @property
    def instruction(self) -> str:
        """VLA instruction string (planning only, no modifiers)."""
        parts = [self.verb.value, self.object]
        if self.relation and self.reference:
            parts.append(self.relation.value)
            parts.append(self.reference)
        if self.goal_state:
            parts.extend(["until", self.goal_state])
        return " ".join(parts)


# --- Step Plan ---


class StepPlan(BaseModel):
    """Phase Chain 1 output: ordered list of action steps."""

    task: str = Field(..., description="Original user instruction")
    steps: list[ActionStep] = Field(
        ..., description="Ordered action steps to complete the task"
    )

    def get_vla_prompt(self, step_index: int) -> str:
        """특정 step의 VLA prompt. runtime_instruction이 있으면 우선 사용."""
        if step_index < 0 or step_index >= len(self.steps):
            raise IndexError(f"step {step_index} out of range [0, {len(self.steps)})")
        step = self.steps[step_index]
        instr = step._runtime_instruction or step.instruction
        return f"Task: {self.task}. Step: {instr}."

    def get_all_objects(self) -> set[str]:
        objects: set[str] = set()
        for step in self.steps:
            objects.add(step.object)
            if step.reference:
                objects.add(step.reference)
        return objects


# ============================================================
# Boot Chain 1: Sub-goal Decomposition
# ============================================================


class TaskDecomposition(BaseModel):
    """Boot Chain 1 output: instruction을 sub-goals로 분해 + dependency 기반 phase 생성."""

    task: str = Field(..., description="Original user instruction")
    sub_goals: list[str] = Field(
        ..., description="All individual sub-goals needed to complete the task"
    )
    phases: list[str] = Field(
        ..., description="Ordered phases — each phase is a natural language instruction combining independent sub-goals"
    )


# ============================================================
# Phase Chain 2: Step Modifier + SAM3 Query (병렬)
# ============================================================


# StepModifier removed — replaced by PickDecision, PlaceDecision, UnstackDecision


# Phase Chain 2 output (per-object) = DetectionQuery (name + query).
# client.py에서 ObjectRegistry.enrich()로 머지.
