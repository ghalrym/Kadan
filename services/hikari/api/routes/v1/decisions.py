from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from api.pydantic_models.decisions import (
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    ScoreQuestion,
)
from api.pydantic_models.inference_task import (
    AdapterSlotMode,
    AdapterTaskClass,
    PersonalAdapterDomain,
    WeightVariant,
    validate_and_normalize_adapter_routing,
)
from api.services.inference import inference
from api.services.inference_http import infer

router = APIRouter(prefix="/v1/decisions", tags=["Decisions"])


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: str = Field(min_length=1, max_length=8000)
    questions: list[DecisionQuestion] = Field(min_length=1, max_length=8)
    weight_variant: WeightVariant | None = Field(
        default=None,
        description="Optional local Inkling 2 Mini weight variant ('base' or 'abliterated') hot-swapped in place without reloading the language worker.",
    )
    task_class: AdapterTaskClass | None = Field(default=None)
    adapter_slot: AdapterSlotMode | None = Field(default=None)
    cognitive_adapter_id: str | None = Field(default=None, max_length=128)
    cognitive_adapter_path: str | None = Field(default=None, max_length=1024)
    domain_adapter_id: str | None = Field(default=None, max_length=128)
    domain_adapter_path: str | None = Field(default=None, max_length=1024)
    domain_adapter_domain: PersonalAdapterDomain | None = Field(default=None)
    web_search_mode: bool = Field(default=False)

    @model_validator(mode="after")
    def validate_questions(self):
        """Validate request-wide keys, nonblank content and serialized size.

        Returns this parsed request; raises typed validation errors for ambiguous question/option
        keys, blank instructions or levels, or a request beyond the size budget."""
        keys = [question.key for question in self.questions]
        if any(not key.strip() for key in keys):
            raise PydanticCustomError(
                "blank_question_key", "Question keys must not be blank"
            )
        for index, key in enumerate(keys):
            if key in keys[:index]:
                raise PydanticCustomError(
                    "duplicate_question_key",
                    'Question key "{key}" is used more than once; each question must have a unique key',
                    {"key": key},
                )
        for question in self.questions:
            if not question.instructions.strip():
                raise PydanticCustomError(
                    "blank_instructions",
                    'Instructions for question "{key}" must not be blank',
                    {"key": question.key},
                )
            if isinstance(question, ChoiceQuestion):
                options = [option.key for option in question.options]
                if any(not option.strip() for option in options):
                    raise PydanticCustomError(
                        "blank_option_key",
                        'Option keys for question "{key}" must not be blank',
                        {"key": question.key},
                    )
                for index, option in enumerate(options):
                    if option in options[:index]:
                        raise PydanticCustomError(
                            "duplicate_option_key",
                            'Option key "{option}" is used more than once in question "{key}"',
                            {"option": option, "key": question.key},
                        )
            if isinstance(question, ScoreQuestion) and any(
                not level.strip() for level in question.levels
            ):
                raise PydanticCustomError(
                    "blank_score_level",
                    'Rubric levels for question "{key}" must not be blank',
                    {"key": question.key},
                )
        if not self.state.strip():
            raise PydanticCustomError("blank_state", "State must not be blank")
        if (
            len(
                self.model_dump_json(
                    exclude={
                        "task_class",
                        "adapter_slot",
                        "cognitive_adapter_id",
                        "cognitive_adapter_path",
                        "domain_adapter_id",
                        "domain_adapter_path",
                        "domain_adapter_domain",
                        "web_search_mode",
                    }
                )
            )
            > 16000
        ):
            raise PydanticCustomError(
                "request_too_large", "The total request must fit 16000 characters"
            )
        effective_slot, clear_adapters = validate_and_normalize_adapter_routing(
            weight_variant=self.weight_variant,
            task_class=self.task_class,
            adapter_slot=self.adapter_slot,
            domain_adapter_domain=self.domain_adapter_domain,
            web_search_mode=self.web_search_mode,
        )
        if clear_adapters:
            self.adapter_slot = effective_slot
            self.cognitive_adapter_id = None
            self.cognitive_adapter_path = None
            self.domain_adapter_id = None
            self.domain_adapter_path = None
            self.domain_adapter_domain = None
        return self


class DecisionResponse(BaseModel):
    answers: list[DecisionAnswer]


class DecisionPlaygroundResponse(BaseModel):
    state: str
    questions: list[DecisionQuestion]
    answers: list[DecisionAnswer]


@router.get("", operation_id="getDecisions")
def get_decisions() -> DecisionPlaygroundResponse:
    """Return blank playground state; no saved questions or model answers are loaded."""
    return DecisionPlaygroundResponse(state="", questions=[], answers=[])


@router.post("", operation_id="evaluateDecisions")
async def evaluate_decisions(
    body: DecisionRequest, request: Request
) -> DecisionResponse:
    """Queue typed single-pass decisions on the language model, preserving validation and disconnect cleanup."""
    try:
        return DecisionResponse(
            answers=await infer(request, inference.submit(body, feature="decisions"))
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(
            502, "The decision model returned an invalid typed response."
        ) from exc
