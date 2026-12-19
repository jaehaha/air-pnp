"""VLM client class — VLM 통신 전용. 이미지+텍스트를 받아 VLM에 질의."""

import base64
import io
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image as PILImage

from prompts import (
    OBJECT_DISCOVERY_PROMPT,
    PART_IDENTIFICATION_PROMPT,
    PICK_MODIFIER_PROMPT,
    PLACE_MODIFIER_PROMPT,
    SAM3_QUERY_PROMPT,
    SCAN_OBJECT_PROMPT,
    STEP_PLANNING_PROMPT,
    SUBGOAL_DECOMPOSITION_PROMPT,
    UNSTACK_MODIFIER_PROMPT,
)
from schemas import (
    ActionStep,
    ActionVerb,
    DetectionQuery,
    ObjectParts,
    ObjectRegistry,
    PickDecision,
    PlaceDecision,
    SceneObjects,
    StepPlan,
    TaskDecomposition,
    UnstackDecision,
)

# .env 로드 (패키지 루트 기준)
load_dotenv(Path(__file__).resolve().parents[0] / ".env")

# Qwen3.5 전용 Thinking Budget 프로세서 (직렬화 문자열)
# _QWEN35_THINKING_BUDGET_PROCESSOR = (
#     '{"callable": "800495a6010000000000008c0a64696c6c2e5'
#     "f64696c6c948c0c5f6372656174655f74797065949394288c03616263948c074142434d6574619493948c2"
#     "25177656e33355468696e6b696e674275646765744c6f67697450726f636573736f72948c2a73676c616e6"
#     "72e7372742e73616d706c696e672e637573746f6d5f6c6f6769745f70726f636573736f72948c1c5468696"
#     "e6b696e674275646765744c6f67697450726f636573736f7294939485947d94288c0a5f5f6d6f64756c655"
#     "f5f948c085f5f6d61696e5f5f948c0f5f5f616e6e6f746174696f6e735f5f947d94288c175448494e4b494"
#     "e475f53544152545f544f4b454e5f49449468008c0a5f6c6f61645f747970659493948c03696e749485945"
#     "2948c155448494e4b494e475f454e445f544f4b454e5f49449468158c114e45575f4c494e455f544f4b454"
#     "e5f49449468157568104a04c9030068164a05c9030068174bc68c075f5f646f635f5f944e8c135f5f61627"
#     "374726163746d6574686f64735f5f9428919475749452948c086275696c74696e73948c077365746174747"
#     '2949394681c8c0c5f5f7175616c6e616d655f5f946806879452302e"}'
# )

_QWEN35_THINKING_BUDGET_PROCESSOR = '{"callable": "8004956b010000000000008c0a64696c6c2e5f64696c6c948c0c5f6372656174655f74797065949394288c03616263948c074142434d6574619493948c225177656e33355468696e6b696e674275646765744c6f67697450726f636573736f72948c2a73676c616e672e7372742e73616d706c696e672e637573746f6d5f6c6f6769745f70726f636573736f72948c1c5468696e6b696e674275646765744c6f67697450726f636573736f7294939485947d94288c0a5f5f6d6f64756c655f5f948c085f5f6d61696e5f5f948c175448494e4b494e475f53544152545f544f4b454e5f4944944a04c903008c155448494e4b494e475f454e445f544f4b454e5f4944944a05c903008c114e45575f4c494e455f544f4b454e5f4944944bc68c075f5f646f635f5f944e8c135f5f61627374726163746d6574686f64735f5f9428919475749452948c086275696c74696e73948c077365746174747294939468158c0c5f5f7175616c6e616d655f5f946806879452302e"}'



class VLMClient:
    """VLM 서버와의 통신 전용. 이미지+텍스트를 받아 VLM에 질의.

    Thinking budget:
      None/0 → thinking OFF (enable_thinking=false)
      >0     → thinking ON with budget limit
    """

    def __init__(self):
        self._base_url = os.environ["VLM_BASE_URL"]
        self._api_key = os.environ.get("VLM_API_KEY", "dummy")
        self._model = os.environ["VLM_MODEL"]
        self._temperature = float(os.environ.get("VLM_TEMPERATURE", "0.5"))
        self._max_tokens = int(os.environ.get("VLM_MAX_TOKENS", "4096"))
        self._llm_cache: dict[int, object] = {}  # budget → ChatOpenAI instance

    def _get_llm(self, thinking_budget: int | None = None):
        """Thinking budget에 따라 LLM 인스턴스 생성.

        Qwen3.5 Thinking 모드:
          - 기본적으로 Thinking ON (무제한). <think>...</think> 블록으로 내부 추론 후 응답.
          - Thinking OFF: extra_body에 "chat_template_kwargs": {"enable_thinking": false} 추가.
          - Thinking ON + budget 제한: custom_logit_processor로 추론 토큰 수 제한.
            budget 없이 보내면 무제한 추론이므로, 반드시 budget을 지정하거나 OFF로 설정.

        Args:
            thinking_budget:
              None/0 → Thinking OFF (enable_thinking=false)
              >0     → Thinking ON + budget 제한 (custom_logit_processor)
        """
        from langchain_openai import ChatOpenAI

        budget = thinking_budget if thinking_budget is not None else 0

        # 캐시된 인스턴스 반환
        if budget in self._llm_cache:
            return self._llm_cache[budget]

        # ---- 현재: Gemma 4 on vLLM (2026-11-16) ----
        # vLLM 은 sglang 전용 custom_logit_processor 를 무시해서 budget 제한이 안 걸림
        # (budget>0 이면 thinking 무제한 → decompose_task 91s 실측). 그래서 budget 은 무시하고
        # VLM_THINKING 환경변수로만 켜고 끔: off(기본) = enable_thinking=false, on = 무제한 thinking.
        thinking_on = os.environ.get("VLM_THINKING", "off").lower() in ("on", "1", "true")
        # chat_template_kwargs 는 vLLM/sglang 전용. OpenAI 공식 API 처럼 모르는 인자를 거부하는
        # 서버면 .env 에 VLM_NO_EXTRA_BODY=1 을 넣어 안 보내게 함.
        no_extra = os.environ.get("VLM_NO_EXTRA_BODY", "").lower() in ("1", "true", "on")
        extra_body = None if no_extra else {
            "chat_template_kwargs": {"enable_thinking": thinking_on},
        }
        llm = ChatOpenAI(
            base_url=self._base_url,
            api_key=self._api_key,
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            extra_body=extra_body,
        )

        # ---- 이전: Qwen3.5 on sglang (budget → custom_logit_processor) — 일단 주석 처리 ----
        # if budget <= 0:
        #     # Thinking OFF: chat_template_kwargs.enable_thinking=false
        #     llm = ChatOpenAI(
        #         base_url=self._base_url,
        #         api_key=self._api_key,
        #         model=self._model,
        #         temperature=self._temperature,
        #         max_tokens=self._max_tokens,
        #         extra_body={
        #             "chat_template_kwargs": {"enable_thinking": False},
        #         },
        #     )
        # else:
        #     # Thinking ON + budget 제한: Qwen3.5 전용 custom_logit_processor 사용
        #     llm = ChatOpenAI(
        #         base_url=self._base_url,
        #         api_key=self._api_key,
        #         model=self._model,
        #         temperature=self._temperature,
        #         max_tokens=self._max_tokens,
        #         extra_body={
        #             "custom_logit_processor": _QWEN35_THINKING_BUDGET_PROCESSOR,
        #             "custom_params": {"thinking_budget": budget},
        #         },
        #     )

        self._llm_cache[budget] = llm
        return llm

    # --------------------------------------------------------
    # Boot Chain 2: Object Discovery (thinking OFF)
    # --------------------------------------------------------
    def discover_objects(
        self,
        instruction: str,
        sub_goals: list[str],
        camera_images: list[np.ndarray | None],
        thinking_budget: int | None = 256,
    ) -> SceneObjects:
        """Boot Chain 2: instruction + sub-goals에 필요한 물체들을 이미지에서 식별."""
        from langchain_core.output_parsers import PydanticOutputParser

        parser = PydanticOutputParser(pydantic_object=SceneObjects)

        # sub-goals를 instruction에 추가
        sub_goals_str = "\n".join(f"  {i + 1}. {sg}" for i, sg in enumerate(sub_goals))
        full_instruction = f"{instruction}\n\nSub-goals to achieve:\n{sub_goals_str}"

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages(
            OBJECT_DISCOVERY_PROMPT, full_instruction, camera_images
        )
        chain = llm.with_config(
            {"run_name": "Object Discovery VLM"}
        ) | parser.with_config({"run_name": "Parse SceneObjects"})
        return chain.invoke(messages)

    # --------------------------------------------------------
    # Boot Chain 2.5: Part Identification (per-object 병렬)
    # --------------------------------------------------------
    def identify_parts(
        self,
        instruction: str,
        sub_goals: list[str],
        camera_images: list[np.ndarray | None],
        scene: SceneObjects,
        thinking_budget: int | None = 256,
        max_workers: int | None = None,
    ) -> SceneObjects:
        """Boot Chain 2.5: 각 object의 functional parts를 병렬로 식별.

        instruction + sub-goals를 context로 전달하여 관련 part를 우선 식별.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        sub_goals_str = "\n".join(f"  {i + 1}. {sg}" for i, sg in enumerate(sub_goals))
        full_instruction = f"{instruction}\n\nSub-goals:\n{sub_goals_str}"

        workers = max_workers or len(scene.objects)

        def _identify_single(obj_name: str) -> tuple[str, ObjectParts | None]:
            try:
                result = self._identify_object_parts(
                    obj_name, full_instruction, camera_images, thinking_budget
                )
                return (obj_name, result)
            except Exception:
                # VLM이 null이나 잘못된 형식 반환 → parts 없음으로 처리
                return (obj_name, ObjectParts(parts=[]))

        # hidden object는 part identification skip
        visible_objects = [obj for obj in scene.objects if not obj.hidden]
        if not visible_objects:
            return scene
        workers = max_workers or len(visible_objects)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_identify_single, obj.name): obj.name
                for obj in visible_objects
            }
            for future in as_completed(futures):
                name, result = future.result()
                if result and result.parts:
                    for obj in scene.objects:
                        if obj.name == name:
                            obj.parts = result.parts
                            break

        return scene

    def _identify_object_parts(
        self,
        object_name: str,
        instruction: str,
        camera_images: list[np.ndarray | None],
        thinking_budget: int | None,
    ) -> ObjectParts:
        """단일 object의 parts 식별."""
        from langchain_core.output_parsers import PydanticOutputParser

        parser = PydanticOutputParser(pydantic_object=ObjectParts)
        prompt = PART_IDENTIFICATION_PROMPT.replace(
            "{object_name}", object_name
        ).replace("{instruction}", instruction)

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages_no_instruction(prompt, camera_images)
        chain = llm.with_config(
            {"run_name": f"Parts: {object_name}"}
        ) | parser.with_config({"run_name": f"Parse Parts: {object_name}"})
        return chain.invoke(messages)

    # --------------------------------------------------------
    # Boot Chain 1: Sub-goal Decomposition
    # --------------------------------------------------------
    def decompose_task(
        self,
        instruction: str,
        camera_images: list[np.ndarray | None],
        thinking_budget: int | None = 128,
    ) -> TaskDecomposition:
        """Boot Chain 1: instruction + 이미지 → ordered sub-goals로 분해.

        가장 먼저 실행. 이미지를 보고 보이지 않는 물체가 있으면 find sub-goal 추가.
        """
        from langchain_core.output_parsers import PydanticOutputParser

        parser = PydanticOutputParser(pydantic_object=TaskDecomposition)

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages(
            SUBGOAL_DECOMPOSITION_PROMPT, instruction, camera_images
        )
        chain = llm.with_config(
            {"run_name": "Sub-goal Decomposition"}
        ) | parser.with_config({"run_name": "Parse TaskDecomposition"})
        return chain.invoke(messages)

    # --------------------------------------------------------
    # Phase Chain 1: Step Planning (thinking 무거움)
    # --------------------------------------------------------
    def generate_step_plan(
        self,
        instruction: str,
        camera_images: list[np.ndarray | None],
        scene_objects: SceneObjects,
        thinking_budget: int | None = 128,
    ) -> StepPlan:
        """Phase Chain 1: flat ordered step list 생성.

        3장 카메라 — top view 기준 planning, side/wrist는 참고.
        """
        from langchain_core.output_parsers import PydanticOutputParser

        parser = PydanticOutputParser(pydantic_object=StepPlan)
        # object + parts 전체 목록 (count 포함)
        lines = []
        for obj in scene_objects.objects:
            count_str = f" (x{obj.count})" if obj.count > 1 else ""
            hidden_str = " [hidden]" if obj.hidden else ""
            lines.append(f"- {obj.name}{count_str}{hidden_str}")
            for p in obj.parts:
                lines.append(f"  - {obj.name} {p.part} (for {', '.join(p.actions)})")
        object_names_str = "\n".join(lines)
        prompt = STEP_PLANNING_PROMPT.replace(
            "{object_names}", object_names_str
        ).replace("{format_instructions}", parser.get_format_instructions())

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages(prompt, instruction, camera_images)
        chain = llm.with_config({"run_name": "Step Planning VLM"}) | parser.with_config(
            {"run_name": "Parse StepPlan"}
        )
        return chain.invoke(messages)

    # --------------------------------------------------------
    # Phase Chain 2: SAM3 Query (object별 병렬)
    # --------------------------------------------------------
    def enrich_sam3_queries(
        self,
        camera_images: list[np.ndarray | None],
        plan: StepPlan,
        registry: ObjectRegistry,
        thinking_budget: int | None = 128,
        max_workers: int | None = None,
    ) -> ObjectRegistry:
        """Phase Chain 2: step에서 사용하는 object에 대해 SAM3 query 생성 (병렬)."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # step에서 사용하는 visible object만 SAM3 query 대상 (hidden은 scan step에서 처리)
        used_objects = plan.get_all_objects() & set(registry.visible_names)
        workers = max_workers or len(used_objects)

        def _query_object(name: str) -> tuple[str, DetectionQuery | None]:
            try:
                dq = self._generate_single_sam3_query(
                    name, camera_images, thinking_budget
                )
                return (name, dq)
            except Exception as e:
                print(f"[warn] SAM3 query failed for '{name}': {e}")
                return (name, None)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_query_object, name): name for name in used_objects}
            for future in as_completed(futures):
                name, dq = future.result()
                if dq:
                    registry.enrich(dq)

        return registry

    def _decide_pick_modifier(
        self,
        step: ActionStep,
        plan: StepPlan,
        wrist_images: list[np.ndarray | None],
        thinking_budget: int | None = 0,
    ) -> PickDecision:
        """pick step의 approach direction 결정 (wrist camera)."""
        from langchain_core.output_parsers import PydanticOutputParser

        plan_str = "\n".join(
            f"  {i}: {s.instruction}" for i, s in enumerate(plan.steps)
        )

        parser = PydanticOutputParser(pydantic_object=PickDecision)
        prompt = (
            PICK_MODIFIER_PROMPT.replace("{object}", step.object)
            .replace("{full_plan}", plan_str)
            .replace("{format_instructions}", parser.get_format_instructions())
        )

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages_no_instruction(prompt, wrist_images)
        chain = llm.with_config(
            {"run_name": f"Pick Modifier: {step.object}"}
        ) | parser.with_config({"run_name": f"Parse Pick: {step.object}"})
        return chain.invoke(messages)

    def _decide_place_modifier(
        self,
        step: ActionStep,
        plan: StepPlan,
        camera_images: list[np.ndarray | None],
        thinking_budget: int | None = 0,
    ) -> PlaceDecision:
        """place step의 relation 확인/수정 (high + wrist camera)."""
        from langchain_core.output_parsers import PydanticOutputParser

        plan_str = "\n".join(
            f"  {i}: {s.instruction}" for i, s in enumerate(plan.steps)
        )

        parser = PydanticOutputParser(pydantic_object=PlaceDecision)
        prompt = (
            PLACE_MODIFIER_PROMPT.replace("{object}", step.object)
            .replace("{reference}", step.reference or "")
            .replace("{planned_relation}", step.relation.value if step.relation else "")
            .replace("{full_plan}", plan_str)
            .replace("{format_instructions}", parser.get_format_instructions())
        )

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages_no_instruction(prompt, camera_images)
        chain = llm.with_config(
            {"run_name": f"Place Modifier: {step.object}"}
        ) | parser.with_config({"run_name": f"Parse Place: {step.object}"})
        return chain.invoke(messages)

    def _decide_unstack_modifier(
        self,
        step: ActionStep,
        plan: StepPlan,
        camera_images: list[np.ndarray | None],
        thinking_budget: int | None = 0,
    ) -> UnstackDecision:
        """unstack step의 placement direction 결정 (high + wrist camera)."""
        from langchain_core.output_parsers import PydanticOutputParser

        plan_str = "\n".join(
            f"  {i}: {s.instruction}" for i, s in enumerate(plan.steps)
        )

        parser = PydanticOutputParser(pydantic_object=UnstackDecision)
        prompt = (
            UNSTACK_MODIFIER_PROMPT.replace("{object}", step.object)
            .replace("{full_plan}", plan_str)
            .replace("{format_instructions}", parser.get_format_instructions())
        )

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages_no_instruction(prompt, camera_images)
        chain = llm.with_config(
            {"run_name": f"Unstack Modifier: {step.object}"}
        ) | parser.with_config({"run_name": f"Parse Unstack: {step.object}"})
        return chain.invoke(messages)

    def _generate_single_sam3_query(
        self,
        object_name: str,
        camera_images: list[np.ndarray | None],
        thinking_budget: int | None,
    ) -> DetectionQuery:
        """단일 object에 대한 SAM3 query + conf 생성."""
        from langchain_core.output_parsers import PydanticOutputParser

        parser = PydanticOutputParser(pydantic_object=DetectionQuery)
        prompt = SAM3_QUERY_PROMPT.replace("{object_name}", object_name)

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages_no_instruction(prompt, camera_images)
        chain = llm.with_config(
            {"run_name": f"SAM3 Query: {object_name}"}
        ) | parser.with_config({"run_name": f"Parse: {object_name}"})
        return chain.invoke(messages)

    def _generate_single_sam3_query_retry(
        self,
        object_name: str,
        failed_queries: list[str],
        camera_images: list[np.ndarray | None],
        thinking_budget: int | None,
    ) -> DetectionQuery:
        """SAM3 query 재생성 — 이전에 실패한 query를 알려주고 다른 query 요청."""
        from langchain_core.output_parsers import PydanticOutputParser

        parser = PydanticOutputParser(pydantic_object=DetectionQuery)
        failed_str = ", ".join(f'"{q}"' for q in failed_queries)
        prompt = SAM3_QUERY_PROMPT.replace("{object_name}", object_name)
        prompt += (
            f"\n\nIMPORTANT: The following queries FAILED to detect this object: [{failed_str}]. "
            f"Generate completely DIFFERENT queries using other visual features."
        )

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages_no_instruction(prompt, camera_images)
        chain = llm.with_config(
            {"run_name": f"SAM3 Query Retry: {object_name}"}
        ) | parser.with_config({"run_name": f"Parse Retry: {object_name}"})
        return chain.invoke(messages)

    # --------------------------------------------------------
    # Scan — runtime에서 hidden object 가시성 확인
    # --------------------------------------------------------
    def scan_object(
        self,
        object_name: str,
        wrist_image: np.ndarray,
        thinking_budget: int | None = 0,
    ) -> bool:
        """Scan: wrist camera로 hidden object가 보이는지 확인.

        VLM에 wrist 이미지 + object name → "yes" or "no"
        SAM3 query/parts 생성은 하지 않음 — 다음 phase 시작 시 처리.

        Returns:
            True if object visible, False otherwise
        """
        print(f"  [scan] Looking for '{object_name}'...")

        prompt = SCAN_OBJECT_PROMPT.replace("{object_name}", object_name)

        llm = self._get_llm(thinking_budget)
        messages = self._build_messages_no_instruction(prompt, [wrist_image])
        response = llm.invoke(messages)

        answer = response.content.strip().lower()
        found = answer.startswith("yes")
        print(f"  [scan] VLM answer: '{answer}' → {'FOUND' if found else 'NOT FOUND'}")

        if found:
            # hidden 해제만 — SAM3 query/parts는 다음 phase에서 처리
            print(f"  [scan] '{object_name}' marked as visible")

        return found

    # --------------------------------------------------------
    # Message builders
    # --------------------------------------------------------
    def _build_messages(
        self, system_prompt: str, instruction: str, camera_images: list
    ) -> list:
        from langchain_core.messages import HumanMessage, SystemMessage

        content = self._encode_camera_images(camera_images)
        content.append({"type": "text", "text": f"Instruction: {instruction}"})
        return [SystemMessage(content=system_prompt), HumanMessage(content=content)]

    def _build_messages_no_instruction(
        self, system_prompt: str, camera_images: list
    ) -> list:
        from langchain_core.messages import HumanMessage, SystemMessage

        content = self._encode_camera_images(camera_images)
        return [SystemMessage(content=system_prompt), HumanMessage(content=content)]

    def _encode_camera_images(self, camera_images: list) -> list[dict]:
        content = []
        cam_names = ["cam_high", "cam_side", "cam_wrist"]
        for i, img in enumerate(camera_images):
            if img is None:
                continue
            name = cam_names[i] if i < len(cam_names) else f"cam_{i}"
            b64 = self._encode_image_b64(img)
            content.append({"type": "text", "text": f"[{name}]"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        return content

    @staticmethod
    def draw_direction_overlay(image: np.ndarray) -> np.ndarray:
        """High camera 이미지 왼쪽 하단에 방향 compass를 오버레이.

        Yellow = position (pick approach): left / right / behind
        Cyan   = direction (push/pull):    leftward / rightward / forward / backward
        """
        import cv2

        img = image.copy()
        h, w = img.shape[:2]

        # compass 중심
        cx, cy = 80, h - 70
        arm = 30

        white = (255, 255, 255)
        shadow = (0, 0, 0)
        yellow = (255, 255, 0)
        cyan = (0, 255, 255)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.35
        thick = 1

        # 배경
        overlay = img.copy()
        cv2.rectangle(overlay, (5, h - 120), (155, h - 15), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

        # 화살표
        cv2.arrowedLine(img, (cx, cy), (cx, cy - arm), white, 1, tipLength=0.25)
        cv2.arrowedLine(img, (cx, cy), (cx, cy + arm), white, 1, tipLength=0.25)
        cv2.arrowedLine(img, (cx, cy), (cx - arm, cy), white, 1, tipLength=0.25)
        cv2.arrowedLine(img, (cx, cy), (cx + arm, cy), white, 1, tipLength=0.25)
        cv2.circle(img, (cx, cy), 2, white, -1)

        def txt(text, pos, col=white):
            cv2.putText(
                img, text, (pos[0] + 1, pos[1] + 1), font, scale, shadow, thick + 1
            )
            cv2.putText(img, text, pos, font, scale, col, thick)

        # 위 = front (position) / backward (direction)
        txt("front", (cx - 13, cy - arm - 14), yellow)
        txt("backward", (cx - 24, cy - arm - 3), cyan)

        # 아래 = forward (direction)
        txt("forward", (cx - 20, cy + arm + 13), cyan)

        # 이미지 왼쪽 = right (position) / rightward (direction)
        txt("right", (cx - arm - 32, cy - 4), yellow)
        txt("rightward", (cx - arm - 50, cy + 8), cyan)

        # 이미지 오른쪽 = left (position) / leftward (direction)
        txt("left", (cx + arm + 5, cy - 4), yellow)
        txt("leftward", (cx + arm + 5, cy + 8), cyan)

        return img

    @staticmethod
    def draw_direction_labels(
        image: np.ndarray,
        top="behind",
        bottom="front",
        left_label="left",
        right_label="right",
    ) -> np.ndarray:
        """이미지 네 변에 방향 라벨만 표시 (compass 없이)."""
        import cv2

        img = image.copy()
        h, w = img.shape[:2]

        white = (255, 255, 255)
        shadow = (0, 0, 0)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thick = 1

        def txt(text, pos):
            cv2.putText(
                img, text, (pos[0] + 1, pos[1] + 1), font, scale, shadow, thick + 2
            )
            cv2.putText(img, text, pos, font, scale, white, thick)

        # 각 변 중앙에 라벨
        txt(top, (w // 2 - len(top) * 7, 20))
        txt(bottom, (w // 2 - len(bottom) * 7, h - 10))
        txt(left_label, (5, h // 2 + 5))
        txt(right_label, (w - len(right_label) * 13 - 5, h // 2 + 5))

        return img

    @staticmethod
    def draw_direction_overlay_side(image: np.ndarray) -> np.ndarray:
        """Side camera 이미지 왼쪽 하단에 방향 compass를 오버레이.

        Side view 방향: 위=left, 아래=right, 왼쪽=backward, 오른쪽=forward
        """
        import cv2

        img = image.copy()
        h, w = img.shape[:2]

        cx, cy = 80, h - 70
        arm = 30

        white = (255, 255, 255)
        shadow = (0, 0, 0)
        yellow = (255, 255, 0)
        cyan = (0, 255, 255)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.35
        thick = 1

        # 배경
        overlay = img.copy()
        cv2.rectangle(overlay, (5, h - 120), (155, h - 15), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

        # 화살표
        cv2.arrowedLine(img, (cx, cy), (cx, cy - arm), white, 1, tipLength=0.25)
        cv2.arrowedLine(img, (cx, cy), (cx, cy + arm), white, 1, tipLength=0.25)
        cv2.arrowedLine(img, (cx, cy), (cx - arm, cy), white, 1, tipLength=0.25)
        cv2.arrowedLine(img, (cx, cy), (cx + arm, cy), white, 1, tipLength=0.25)
        cv2.circle(img, (cx, cy), 2, white, -1)

        def txt(text, pos, col=white):
            cv2.putText(
                img, text, (pos[0] + 1, pos[1] + 1), font, scale, shadow, thick + 1
            )
            cv2.putText(img, text, pos, font, scale, col, thick)

        # 위 = left (position) / leftward (direction)
        txt("left", (cx - 10, cy - arm - 14), yellow)
        txt("leftward", (cx - 22, cy - arm - 3), cyan)

        # 아래 = right (position) / rightward (direction)
        txt("right", (cx - 13, cy + arm + 13), yellow)
        txt("rightward", (cx - 24, cy + arm + 24), cyan)

        # 왼쪽 = backward (direction) / front (position)
        txt("front", (cx - arm - 32, cy - 4), yellow)
        txt("backward", (cx - arm - 50, cy + 8), cyan)

        # 오른쪽 = forward (direction)
        txt("forward", (cx + arm + 5, cy + 3), cyan)

        return img

    @staticmethod
    def _encode_image_b64(image: np.ndarray) -> str:
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        buf = io.BytesIO()
        PILImage.fromarray(image).save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
