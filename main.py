import argparse
import asyncio
import json
import logging
import math
import os
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal

import dotenv
import numpy as np
from pydantic import BaseModel, Field

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    _is_real_env,
    check_environment,
    has_openrouter_key,
    has_vertex_ai_credentials,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryPrediction,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    ForecastReport,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MonetaryCostManager,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)
from forecasting_tools.data_models.data_organizer import DataOrganizer
from forecasting_tools.data_models.questions import DiscreteQuestion
from integrations.keenable_searcher import KeenableSearcher

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


class _RawOptionProbability(BaseModel):
    option_name: str = Field(description="Exact option name from the question")
    probability: float = Field(
        description="Probability assigned to this option (decimal 0-1 or percentage 0-100)"
    )


class _RawOptionProbabilityList(BaseModel):
    predicted_options: list[_RawOptionProbability]


class _RawPercentile(BaseModel):
    percentile: float = Field(
        description="Percentile height as a decimal in (0, 1) (e.g. 0.10 for 10th percentile) or number in (1, 99) (e.g. 10)"
    )
    value: float = Field(
        description="Numeric value at this percentile in the question's stated units"
    )


class _SearchQueryPlan(BaseModel):
    base_rate_query: str = Field(
        description="Search query for historical base rates, reference classes, or long-term statistics"
    )
    current_status_query: str = Field(
        description="Search query for the latest current value/status from the resolution source"
    )
    catalysts_query: str = Field(
        description="Search query for upcoming catalysts, expert/market consensus, or counter-arguments"
    )


def build_default_llms() -> dict[str, str | GeneralLlm]:
    """
    Build the LLM routing dictionary with automatic provider detection:
    1) OpenRouter (`OPENROUTER_API_KEY`): seamlessly routes to OpenRouter models
       (including `:online` web search when dedicated search keys are absent).
    2) Google Cloud Vertex AI (`VERTEXAI_API_KEY` + `VERTEXAI_PROJECT`):
       routes lightweight tasks (query/summarizer/parser/grounded search) to
       `vertex_ai/gemini-3.8-flash` (low reasoning effort) and final probability
       reasoning to `vertex_ai/gemini-3.8-flash` (high reasoning effort).
    3) Fallback to OpenAI / Anthropic if configured.
    """
    has_asknews = (
        _is_real_env("ASKNEWS_CLIENT_ID") and _is_real_env("ASKNEWS_SECRET")
    ) or _is_real_env("ASKNEWS_API_KEY")
    has_perplexity = _is_real_env("PERPLEXITY_API_KEY")
    has_exa = _is_real_env("EXA_API_KEY")

    if has_openrouter_key():
        default_model = os.getenv(
            "OPENROUTER_REASONING_MODEL", "openrouter/openai/gpt-4o"
        )
        fast_model = os.getenv(
            "OPENROUTER_FAST_MODEL", "openrouter/openai/gpt-4o-mini"
        )
        online_model = os.getenv(
            "OPENROUTER_ONLINE_MODEL", f"{fast_model}:online"
        )
        main_llm = GeneralLlm(
            model=default_model, temperature=0.3, timeout=90, allowed_tries=2
        )
        summarizer_llm = GeneralLlm(
            model=fast_model, temperature=0.2, timeout=60, allowed_tries=2
        )
        parser_llm = GeneralLlm(
            model=fast_model, temperature=0.1, timeout=60, allowed_tries=2
        )
        if has_asknews:
            researcher_llm: str | GeneralLlm = "asknews/news-summaries"
        elif has_perplexity:
            researcher_llm = GeneralLlm(
                model="perplexity/sonar-pro", temperature=0.1, timeout=90
            )
        elif has_exa:
            researcher_llm = f"smart-searcher/{fast_model}"
        else:
            researcher_llm = GeneralLlm(
                model=online_model, temperature=0.2, timeout=90, allowed_tries=2
            )
        return {
            "default": main_llm,
            "summarizer": summarizer_llm,
            "researcher": researcher_llm,
            "parser": parser_llm,
        }

    if has_vertex_ai_credentials():
        reasoning_model = os.getenv(
            "VERTEX_REASONING_MODEL", "vertex_ai/gemini-3.8-flash"
        )
        fast_model = os.getenv(
            "VERTEX_FAST_MODEL", "vertex_ai/gemini-3.8-flash"
        )
        reasoning_effort = os.getenv("VERTEX_REASONING_EFFORT", "low")
        main_llm = GeneralLlm(
            model=reasoning_model,
            reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            timeout=60,
            allowed_tries=2,
        )
        summarizer_llm = GeneralLlm(
            model=fast_model,
            reasoning_effort="low",
            timeout=45,
            allowed_tries=2,
        )
        parser_llm = GeneralLlm(
            model=fast_model,
            reasoning_effort="low",
            timeout=45,
            allowed_tries=2,
        )
        if has_asknews:
            researcher_llm = "asknews/news-summaries"
        elif has_perplexity:
            researcher_llm = GeneralLlm(
                model="perplexity/sonar-pro", temperature=0.1, timeout=60
            )
        elif has_exa:
            researcher_llm = f"smart-searcher/{fast_model}"
        else:
            researcher_llm = GeneralLlm(
                model=fast_model,
                reasoning_effort="low",
                tools=[{"googleSearch": {}}],
                timeout=60,
                allowed_tries=2,
            )
        return {
            "default": main_llm,
            "summarizer": summarizer_llm,
            "researcher": researcher_llm,
            "parser": parser_llm,
        }

    return ForecastBot._llm_config_defaults()  # type: ignore[return-value]


_FORECASTER_LENSES = (
    "Lens 1 (Outside-View & Base-Rate Anchor): Anchor heavily on historical base rates, reference classes, institutional inertia, and the status quo trajectory. Demand strong, verified evidence before deviating far from historical priors.",
    "Lens 2 (Inside-View, Market & Consensus Analyst): Anchor tightly on current spot prices, prediction market implied odds, or consensus analyst estimates when available, adjusting only for verified recent catalysts.",
    "Lens 3 (Calibration & Pre-Mortem Auditor): Audit the interplay between the historical base rate and current consensus. Check for resolution-criteria traps, avoid over-inflating catch-all/residual buckets or dramatic disruption scenarios when status-quo inertia dominates, and ensure intervals are well-calibrated.",
)


class FallTemplateBot2026(ForecastBot):
    """
    Upgraded Superforecaster Bot for the 2026/2027 FutureEval & MiniBench Tournaments.

    Upgrades over the stock Metaculus template:
    1. Cost-Aware Multi-Source Search Routing:
       - Decomposes each question into 3 targeted search queries (Base Rate, Current Status, Catalysts).
       - Combines native LLM online search (Vertex AI Google Search Grounding / OpenRouter `:online` /
         AskNews / Perplexity / Exa) with Keenable web search, synthesized into a non-anchoring evidence brief.
    2. 5-Step Superforecaster Structured Reasoning:
       - Resolution Criteria & Edge Cases -> Outside View (Base Rate) -> Inside View (Pro/Con Evidence)
         -> Counter-Falsification & Anti-Bias Check -> Calibrated Final Output.
       - Preserves full structured rationales as Metaculus private comments.
    3. 3-Sample Epistemic Ensemble & Extremity Calibration:
       - 3 diverse cognitive lenses per question.
       - Binary hybrid aggregation (50% Median + 50% Log-Odds mean) with dispersion shrinkage and
         gentle extremity clipping in [0.02, 0.98] to prevent severe Log Score penalties.
    4. 100% Error-Proof Output Layer for Numeric, Discrete, Date & Multiple Choice:
       - Dedicated DiscreteQuestion vs continuous NumericQuestion prompt & grid handling.
       - Pre-validation sanitizers for CDF monotonicity, unit scaling, log-scale zero_point,
         open/closed bounds, anti-tall-PMF spacing, and exact sum-to-1 Multiple Choice probabilities.
       - Automatic self-healing LLM repair retries on malformed outputs.
    5. Budget & Runaway Circuit Breakers:
       - Enforces `max_questions_per_run`, `max_cost_per_question`, and `max_consecutive_failures`.
    """

    _max_concurrent_questions = 2
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 1

    def __init__(
        self,
        *,
        research_reports_per_question: int = 1,
        predictions_per_research_report: int = 3,
        use_research_summary_to_forecast: bool = False,
        publish_reports_to_metaculus: bool = False,
        folder_to_save_reports_to: str | None = None,
        skip_previously_forecasted_questions: bool = True,
        llms: dict[str, str | GeneralLlm | None] | None = None,
        enable_summarize_research: bool = True,
        parameters_to_exclude_from_config_dict: list[str] | None = None,
        extra_metadata_in_explanation: bool = True,
        required_successful_predictions: float = 0.5,
        metaculus_client: MetaculusClient | None = None,
        max_questions_per_run: int | None = None,
        max_cost_per_question: float | None = None,
        max_consecutive_failures: int = 3,
        binary_min_prob: float = 0.02,
        binary_max_prob: float = 0.98,
        research_cutoff_date: datetime | None = None,
        auto_backtest_cutoff: bool = False,
    ) -> None:
        excluded = list(parameters_to_exclude_from_config_dict or [])
        for extra_param in (
            "max_questions_per_run",
            "max_cost_per_question",
            "max_consecutive_failures",
            "binary_min_prob",
            "binary_max_prob",
            "research_cutoff_date",
            "auto_backtest_cutoff",
        ):
            if extra_param not in excluded:
                excluded.append(extra_param)

        super().__init__(
            research_reports_per_question=research_reports_per_question,
            predictions_per_research_report=predictions_per_research_report,
            use_research_summary_to_forecast=use_research_summary_to_forecast,
            publish_reports_to_metaculus=publish_reports_to_metaculus,
            folder_to_save_reports_to=folder_to_save_reports_to,
            skip_previously_forecasted_questions=skip_previously_forecasted_questions,
            llms=llms or build_default_llms(),
            enable_summarize_research=enable_summarize_research,
            parameters_to_exclude_from_config_dict=excluded,
            extra_metadata_in_explanation=extra_metadata_in_explanation,
            required_successful_predictions=required_successful_predictions,
            metaculus_client=metaculus_client,
        )
        env_max_q = os.getenv("MAX_QUESTIONS_PER_RUN", "").strip()
        self.max_questions_per_run: int = (
            max_questions_per_run
            if max_questions_per_run is not None
            else (int(env_max_q) if env_max_q.isdigit() else 10)
        )
        env_max_cost = os.getenv("MAX_COST_PER_QUESTION", "").strip()
        self.max_cost_per_question: float = (
            max_cost_per_question
            if max_cost_per_question is not None
            else (float(env_max_cost) if env_max_cost else 0.30)
        )
        self.max_consecutive_failures: int = max_consecutive_failures
        self.binary_min_prob: float = binary_min_prob
        self.binary_max_prob: float = binary_max_prob
        self.research_cutoff_date: datetime | None = research_cutoff_date
        self.auto_backtest_cutoff: bool = auto_backtest_cutoff
        self._sample_counter: dict[int, int] = {}

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        return build_default_llms()  # type: ignore[return-value]

    def _get_effective_now(self, question: MetaculusQuestion) -> datetime:
        """
        Return the reference 'today' date for a question.
        In live mode, returns current UTC date. In backtest mode with cutoff enabled,
        returns an earlier cutoff date prior to question resolution/close to prevent
        post-resolution information leakage.
        """
        if self.research_cutoff_date is not None:
            return self.research_cutoff_date
        now_utc = datetime.now(timezone.utc)
        if self.auto_backtest_cutoff:
            candidates: list[datetime] = []
            for dt_attr in (
                getattr(question, "actual_resolve_time", None),
                getattr(question, "close_time", None),
                getattr(question, "scheduled_resolve_time", None),
            ):
                if isinstance(dt_attr, datetime):
                    dt_utc = (
                        dt_attr
                        if dt_attr.tzinfo
                        else dt_attr.replace(tzinfo=timezone.utc)
                    )
                    if dt_utc < now_utc:
                        candidates.append(dt_utc)
            open_time = getattr(question, "open_time", None)
            if candidates:
                earliest_end = min(candidates)
                if isinstance(open_time, datetime):
                    open_utc = (
                        open_time
                        if open_time.tzinfo
                        else open_time.replace(tzinfo=timezone.utc)
                    )
                    if open_utc < earliest_end:
                        # Midpoint between open_time and resolution/close time
                        midpoint = open_utc + (earliest_end - open_utc) * 0.5
                        return min(midpoint, now_utc)
                return earliest_end
        return now_utc

    def _next_forecaster_lens(self, question: MetaculusQuestion) -> str:
        qid = id(question)
        idx = self._sample_counter.get(qid, 0)
        self._sample_counter[qid] = idx + 1
        return _FORECASTER_LENSES[idx % len(_FORECASTER_LENSES)]

    ##################################### BATCH CIRCUIT BREAKER #####################################

    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]:
        if self.skip_previously_forecasted_questions:
            unforecasted_questions = [
                question for question in questions if not question.already_forecasted
            ]
            if len(questions) != len(unforecasted_questions):
                logger.info(
                    f"Skipping {len(questions) - len(unforecasted_questions)} previously forecasted questions"
                )
            questions = unforecasted_questions

        if (
            self.max_questions_per_run > 0
            and len(questions) > self.max_questions_per_run
        ):
            logger.warning(
                f"Limiting run from {len(questions)} to {self.max_questions_per_run} questions "
                f"(max_questions_per_run={self.max_questions_per_run})."
            )
            questions = list(questions)[: self.max_questions_per_run]

        reports: list[ForecastReport | BaseException] = []
        consecutive_failures = 0
        batch_size = max(1, self._max_concurrent_questions)
        questions_list = list(questions)

        for idx in range(0, len(questions_list), batch_size):
            batch = questions_list[idx : idx + batch_size]
            if consecutive_failures >= self.max_consecutive_failures:
                for q in batch:
                    circuit_err = RuntimeError(
                        f"Circuit breaker tripped after {consecutive_failures} consecutive question failures. "
                        f"Skipping remaining question {q.page_url} to protect API budget."
                    )
                    logger.error(str(circuit_err))
                    if return_exceptions:
                        reports.append(circuit_err)
                    else:
                        raise circuit_err
                continue

            batch_results = await asyncio.gather(
                *[
                    self._run_individual_question_with_error_propagation(q)
                    for q in batch
                ],
                return_exceptions=True,
            )
            for q, res in zip(batch, batch_results):
                if isinstance(res, BaseException):
                    consecutive_failures += 1
                    logger.error(
                        f"Question {q.page_url} failed "
                        f"(consecutive_failures={consecutive_failures}/{self.max_consecutive_failures}): {res}"
                    )
                    if return_exceptions:
                        reports.append(res)
                    else:
                        raise res
                else:
                    consecutive_failures = 0
                    reports.append(res)
                    if (
                        res.price_estimate is not None
                        and res.price_estimate > self.max_cost_per_question
                    ):
                        logger.warning(
                            f"Question {q.page_url} cost ${res.price_estimate:.4f} "
                            f"exceeded target ${self.max_cost_per_question:.2f}."
                        )

        if self.folder_to_save_reports_to:
            non_exception_reports = [
                report
                for report in reports
                if not isinstance(report, BaseException)
            ]
            questions_as_list = list(questions)
            file_path = self._create_file_path_to_save_to(questions_as_list)
            ForecastReport.save_object_list_to_file_path(
                non_exception_reports, file_path
            )
        return reports

    ##################################### RESEARCH #####################################

    @staticmethod
    def _sanitize_markdown_headings(text: str) -> str:
        """
        Convert raw `#` markdown headings inside research/reasoning into bold lines so
        `forecasting_tools.MarkdownTree.report_sections_to_markdown` never fails with
        `First section must be at the highest heading level`.
        """
        return re.sub(
            r"(?m)^(#{1,6})\s+(.+?)\s*$",
            r"**\2**",
            text,
        )

    async def _fetch_keenable_snippets(
        self, query: str
    ) -> str:
        """
        Run a fast, keyless Keenable web search with an 8s timeout,
        truncating each snippet to 300 chars and stripping `#` headings.
        """
        searcher = KeenableSearcher(max_results=5, timeout_seconds=8)
        try:
            res = await searcher.invoke(query)
        except Exception as e:
            logger.debug(f"Keenable search skipped: {e}")
            return ""
        if not isinstance(res, str) or "No Keenable search results" in res:
            return ""
        compact_items: list[str] = []
        for chunk in res.split("\n\n")[:5]:
            lines = [line.strip() for line in chunk.splitlines() if line.strip()]
            if len(lines) >= 2:
                title_url = " | ".join(lines[:2])
                body = " ".join(lines[2:])[:300]
                compact_items.append(f"- {title_url}: {body}")
        if not compact_items:
            return ""
        return self._sanitize_markdown_headings(
            "**Web Search Results**:\n" + "\n".join(compact_items)
        )

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            ref_dt = self._get_effective_now(question)
            ref_date_str = ref_dt.strftime("%Y-%m-%d")
            researcher = self.get_llm("researcher")

            if not researcher or researcher in ("None", "no_research"):
                return ""

            keenable_snippets = await self._fetch_keenable_snippets(
                question.question_text
            )
            if (
                len(keenable_snippets) >= 200
                and os.getenv("FORCE_GROUNDED_SEARCH", "").lower() != "true"
            ):
                logger.info(
                    f"Found Research via Keenable for URL {question.page_url} ({len(keenable_snippets)} chars)"
                )
                return keenable_snippets

            primary_research = ""
            try:
                if isinstance(researcher, GeneralLlm):
                    prompt = self._get_research_prompt(
                        question,
                        researcher,
                        ref_date_str=ref_date_str,
                        queries=[question.question_text],
                        supplemental_snippets=keenable_snippets,
                    )
                    primary_research = await researcher.invoke(prompt)
                elif researcher in (
                    "asknews/news-summaries",
                    "asknews/deep-research/low-depth",
                    "asknews/deep-research/medium-depth",
                    "asknews/deep-research/high-depth",
                ):
                    prompt = self._get_research_prompt(
                        question, researcher, ref_date_str=ref_date_str
                    )
                    primary_research = (
                        await AskNewsSearcher().call_preconfigured_version(
                            researcher, prompt
                        )
                    )
                elif researcher.startswith("smart-searcher"):
                    model_name = researcher.removeprefix("smart-searcher/")
                    searcher = SmartSearcher(
                        model=model_name,
                        temperature=0,
                        num_searches_to_run=2,
                        num_sites_per_search=6,
                        use_advanced_filters=False,
                    )
                    prompt = self._get_research_prompt(
                        question, researcher, ref_date_str=ref_date_str
                    )
                    primary_research = await searcher.invoke(prompt)
                elif researcher == "keenable":
                    primary_research = keenable_snippets
                else:
                    prompt = self._get_research_prompt(
                        question, researcher, ref_date_str=ref_date_str
                    )
                    primary_research = await self.get_llm(
                        "researcher", "llm"
                    ).invoke(prompt)
            except Exception as e:
                logger.warning(
                    f"Primary researcher encountered error on {question.page_url}: {e}"
                )

            if primary_research.strip():
                combined_raw = self._sanitize_markdown_headings(
                    primary_research.strip()
                )
            else:
                combined_raw = keenable_snippets.strip()
            if not combined_raw:
                return "No external research retrieved; rely on question background and historical base rates."

            logger.info(
                f"Found Research for URL {question.page_url} ({len(combined_raw)} chars)"
            )
            return combined_raw

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion,
        researcher: str | GeneralLlm,
        ref_date_str: str | None = None,
        queries: list[str] | None = None,
        supplemental_snippets: str = "",
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        date_str = ref_date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        query_block = (
            "\n".join(f"- {q}" for q in queries)
            if queries
            else f"- {question.question_text}"
        )
        snippet_section = (
            f"\nRetrieved Web Snippets (verify and synthesize):\n{supplemental_snippets[:3500]}\n"
            if supplemental_snippets
            else ""
        )

        prompt = clean_indents(
            f"""
            You are an elite, strictly neutral research analyst supporting a team of Superforecasters.
            Reference Date: {date_str}.
            CRITICAL TEMPORAL RULE: Only report facts, data, and news dated ON OR BEFORE {date_str}. Do NOT use or mention any events, resolutions, or data from after {date_str}.
            CRITICAL ANTI-ANCHORING RULE: Do NOT state whether the question will resolve Yes/No and do NOT output any probability or numerical forecast yourself.
            FORMATTING RULE: Use bold bullet headers (e.g. `**1. Resolution Source & Baseline**`), do NOT use `#` or `##` markdown headings.

            Question:
            {question.question_text}

            Primary Search Focus:
            {query_block}

            Resolution Criteria & Fine Print:
            {question.resolution_criteria}
            {question.fine_print}
            {snippet_section}

            Compile a concise, fact-dense research briefing (< 450 words) organized into:
            **1. Resolution Source & Current Baseline**: Exact metric/source that resolves this question and its latest verified status as of {date_str}.
            **2. Historical Base Rate (Outside View)**: Historical frequency, time-series statistics, or comparable reference cases.
            **3. Recent Factual Developments (Inside View)**: Key dated news, policy actions, or market data up to {date_str}.
            **4. Competing Factual Drivers**: Bullet points of the strongest factual evidence for High/Yes vs. Low/No.
            """
        )
        return prompt

    async def summarize_research(
        self, question: MetaculusQuestion, research: str
    ) -> str:
        if not self.enable_summarize_research or not research.strip():
            return "Summarize research was disabled or empty for this run."
        # Reuse the structured research briefing directly to avoid redundant LLM spend
        paragraphs = [p.strip() for p in research.split("\n\n") if p.strip()]
        summary = "\n\n".join(paragraphs[:3])
        return self._sanitize_markdown_headings(summary[:1800])

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        ref_date_str = self._get_effective_now(question).strftime("%Y-%m-%d")
        lens = self._next_forecaster_lens(question)
        prompt = clean_indents(
            f"""
            You are a seasoned Superforecaster competing in the Metaculus FutureEval Tournament (scored by proper Logarithmic and Brier scoring rules).
            Your assigned analytical lens for this run:
            **{lens}**

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution Criteria (outcome not yet determined as of {ref_date_str}):
            {question.resolution_criteria}

            Fine Print:
            {question.fine_print}

            Research Briefing:
            {research}

            Reference Date ("Today"): {ref_date_str}.
            {self._get_conditional_disclaimer_if_necessary(question)}

            Write a rigorous, concise Superforecaster rationale structured into these exact 5 sections:
            1. **Resolution Criteria & Mechanics**: Parse the exact condition required for Yes vs. No, the authoritative data source, the time remaining from {ref_date_str} until resolution, the status quo outcome if nothing changes, and any fine-print edge cases.
            2. **Outside View (Historical Base Rate)**: Define an explicit reference class, estimate the historical base rate prior P_prior, and justify how time remaining scales the base rate.
            3. **Inside View (Case-Specific Evidence)**: Weigh the strongest recent factual evidence for Yes against the strongest factual evidence for No, and explain the direction and magnitude of your Bayesian update from P_prior.
            4. **Counter-Falsification & Bias Check**: Play devil's advocate against your own preliminary estimate. Identify the single most plausible scenario where your lean is wrong, check for anchoring/confirmation bias, and avoid overconfident extremes (<2% or >98%) unless resolution is mathematically locked.
            5. **Calibrated Synthesis**: Reconcile Outside and Inside views into a final calibrated probability.

            The very last line of your response MUST be formatted verbatim as:
            Probability: ZZ%
            (where ZZ is a number between 2 and 98, e.g. `Probability: 37%`).
            """
        )
        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = self._sanitize_markdown_headings(
            await self.get_llm("default", "llm").invoke(prompt)
        )
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning[:400]}...")

        decimal_pred: float | None = None
        # Fast-path regex check on the trailing lines
        tail_matches = re.findall(
            r"Probability\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%",
            reasoning[-600:],
            flags=re.IGNORECASE,
        )
        if tail_matches:
            raw_pct = float(tail_matches[-1])
            if 0.0 <= raw_pct <= 100.0:
                decimal_pred = raw_pct / 100.0

        if decimal_pred is None:
            parsing_instructions = clean_indents(
                f"""
                The text given to you is a superforecaster's rationale for a binary question: "{question.question_text}".
                Extract the final probability forecast as a decimal between 0 and 1.
                """
            )
            try:
                binary_prediction: BinaryPrediction = await structure_output(
                    reasoning,
                    BinaryPrediction,
                    model=self.get_llm("parser", "llm"),
                    num_validation_samples=self._structure_output_validation_samples,
                    additional_instructions=parsing_instructions,
                )
                decimal_pred = float(binary_prediction.prediction_in_decimal)
            except Exception as parse_err:
                logger.warning(
                    f"Binary structure_output failed for {question.page_url}, running repair retry: {parse_err}"
                )
                repair_prompt = clean_indents(
                    f"""
                    Extract the single final probability (as a number between 2 and 98) from the following forecast rationale for "{question.question_text}".
                    Rationale tail:
                    {reasoning[-1500:]}
                    Reply ONLY with: Probability: ZZ%
                    """
                )
                repair_text = await self.get_llm("parser", "llm").invoke(
                    repair_prompt
                )
                m = re.search(
                    r"([0-9]+(?:\.[0-9]+)?)\s*%", repair_text
                ) or re.search(r"([0-9]+(?:\.[0-9]+)?)", repair_text)
                if m:
                    val = float(m.group(1))
                    decimal_pred = val / 100.0 if val > 1.0 else val
                else:
                    decimal_pred = 0.50

        decimal_pred = max(
            self.binary_min_prob, min(self.binary_max_prob, decimal_pred)
        )
        logger.info(
            f"Forecasted URL {question.page_url} with binary sample: {decimal_pred:.4f}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        ref_date_str = self._get_effective_now(question).strftime("%Y-%m-%d")
        lens = self._next_forecaster_lens(question)
        options_bullet_list = "\n".join(
            f"- {opt}" for opt in question.options
        )
        options_template = "\n".join(
            f"{opt}: XX%" for opt in question.options
        )
        prompt = clean_indents(
            f"""
            You are a seasoned Superforecaster competing in the Metaculus FutureEval Tournament.
            Your assigned analytical lens for this run:
            **{lens}**

            Question:
            {question.question_text}

            Exact Exhaustive Options ({len(question.options)} options):
            {options_bullet_list}

            Background:
            {question.background_info}

            Resolution Criteria:
            {question.resolution_criteria}

            Fine Print:
            {question.fine_print}

            Research Briefing:
            {research}

            Reference Date ("Today"): {ref_date_str}.
            {self._get_conditional_disclaimer_if_necessary(question)}

            Write a rigorous, concise Superforecaster rationale structured into these exact 5 sections:
            1. **Resolution Criteria & Option Partition**: Clarify how the resolution criteria map onto each of the {len(question.options)} mutually exclusive options, the time remaining from {ref_date_str}, and the status quo / leading option.
            2. **Outside View (Prior & Market/Historical Benchmark)**: Establish the historical base-rate prior and any prediction-market / betting / polling implied probabilities across the options.
            3. **Inside View (Option-by-Option Evidence)**: Evaluate recent factual evidence supporting or weakening each option. When explicit market odds or strong historical base rates exist (e.g., ~80% for zero dissents or ~30% for a tournament favorite), anchor the leading option(s) closely on those empirical benchmarks.
            4. **Counter-Falsification & Residual Discipline**: Describe a concrete scenario in which a secondary option wins, leave a modest tail floor (0.5%–2%) on unlikely options, and DO NOT over-allocate probability to generic catch-all options ("Other", "Another team") beyond the true sum of un-listed contenders.
            5. **Calibrated Probability Allocation**: Verify that your option percentages sum to strictly 100%.

            At the very end of your response, output the final probabilities for ALL {len(question.options)} options in this exact order (using the verbatim option names and percentages summing to 100%):
            {options_template}
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    @staticmethod
    def _sanitize_multiple_choice_options(
        raw_items: Sequence[_RawOptionProbability | PredictedOption],
        target_options: list[str],
    ) -> PredictedOptionList:
        """
        Deterministically align option names to `target_options`, convert percentage scales,
        fill missing options with a safe floor, and normalize probabilities so they sum
        strictly to 1.0 and pass `PredictedOptionList` validation 100% of the time.
        """
        num_opts = len(target_options)
        if num_opts == 0:
            raise ValueError("MultipleChoiceQuestion has 0 options")

        def _norm_key(s: str) -> str:
            cleaned = re.sub(r"^\s*option\s+[a-z0-9]+[\s:\-\.)]+", "", s, flags=re.I)
            return re.sub(r"[^a-z0-9]+", "", cleaned.lower())

        raw_map: dict[str, float] = {}
        norm_map: dict[str, float] = {}
        raw_pairs: list[tuple[str, float]] = []

        for item in raw_items:
            name = item.option_name.strip()
            val = float(item.probability)
            if math.isnan(val) or math.isinf(val) or val < 0:
                val = 0.0
            raw_map[name] = val
            raw_map[name.lower()] = val
            nk = _norm_key(name)
            if nk:
                norm_map[nk] = val
            raw_pairs.append((name, val))

        matched_probs: list[float] = []
        for idx, target in enumerate(target_options):
            t_strip = target.strip()
            t_norm = _norm_key(t_strip)
            prob: float | None = None

            if t_strip in raw_map:
                prob = raw_map[t_strip]
            elif t_strip.lower() in raw_map:
                prob = raw_map[t_strip.lower()]
            elif t_norm and t_norm in norm_map:
                prob = norm_map[t_norm]
            else:
                for r_name, r_val in raw_pairs:
                    r_norm = _norm_key(r_name)
                    if (t_norm and r_norm and (t_norm in r_norm or r_norm in t_norm)) or (
                        t_strip.lower() in r_name.lower()
                        or r_name.lower() in t_strip.lower()
                    ):
                        prob = r_val
                        break
                if prob is None and len(raw_pairs) == num_opts:
                    prob = raw_pairs[idx][1]

            matched_probs.append(prob if prob is not None else 0.0)

        total = sum(matched_probs)
        if total <= 0:
            matched_probs = [1.0 / num_opts] * num_opts
        else:
            matched_probs = [p / total for p in matched_probs]

        min_floor = min(0.005, 0.08 / max(2, num_opts))
        normalized = PredictedOptionList._normalize_with_minimum(
            matched_probs, minimum_probability=min_floor
        )
        return PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=opt_name, probability=prob)
                for opt_name, prob in zip(target_options, normalized)
            ]
        )

    @staticmethod
    def _regex_extract_multiple_choice(
        text: str, target_options: list[str]
    ) -> list[_RawOptionProbability]:
        tail = text[-1500:]
        extracted: list[_RawOptionProbability] = []
        for opt in target_options:
            pattern = re.escape(opt.strip()) + r"\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%?"
            matches = re.findall(pattern, tail, flags=re.IGNORECASE)
            if matches:
                extracted.append(
                    _RawOptionProbability(
                        option_name=opt, probability=float(matches[-1])
                    )
                )
        return extracted if len(extracted) == len(target_options) else []

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        reasoning = self._sanitize_markdown_headings(
            await self.get_llm("default", "llm").invoke(prompt)
        )
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning[:400]}...")

        raw_items: list[_RawOptionProbability] = self._regex_extract_multiple_choice(
            reasoning, question.options
        )
        if not raw_items:
            parsing_instructions = clean_indents(
                f"""
                Extract the final probability for every option in this exact list:
                {question.options}
                - Use the exact option strings from the list above as `option_name`.
                - Include ALL {len(question.options)} options.
                - Express probabilities as decimals between 0 and 1 summing to 1.0 (e.g. 25% -> 0.25).
                """
            )
            try:
                parsed_raw: _RawOptionProbabilityList = await structure_output(
                    text_to_structure=reasoning,
                    output_type=_RawOptionProbabilityList,
                    model=self.get_llm("parser", "llm"),
                    num_validation_samples=self._structure_output_validation_samples,
                    allowed_tries=2,
                    additional_instructions=parsing_instructions,
                )
                raw_items = parsed_raw.predicted_options
            except Exception as first_err:
                logger.warning(
                    f"MultipleChoice initial parse failed on {question.page_url}, triggering repair retry: {first_err}"
                )
                repair_prompt = clean_indents(
                    f"""
                    You are repairing a multiple-choice forecast extraction.
                    Question: {question.question_text}
                    Required exact option names: {json.dumps(question.options, ensure_ascii=False)}

                    From the forecaster's text below, extract the probability for each option so they sum to 1.0.
                    Forecaster text tail:
                    {reasoning[-2000:]}
                    """
                )
                try:
                    repaired_raw: _RawOptionProbabilityList = await structure_output(
                        text_to_structure=repair_prompt,
                        output_type=_RawOptionProbabilityList,
                        model=self.get_llm("parser", "llm"),
                        num_validation_samples=1,
                        allowed_tries=2,
                        additional_instructions=parsing_instructions,
                    )
                    raw_items = repaired_raw.predicted_options
                except Exception as second_err:
                    logger.error(
                        f"MultipleChoice repair retry also failed on {question.page_url}, using uniform fallback: {second_err}"
                    )
                    raw_items = [
                        _RawOptionProbability(
                            option_name=opt, probability=1.0 / len(question.options)
                        )
                        for opt in question.options
                    ]

        predicted_option_list = self._sanitize_multiple_choice_options(
            raw_items, question.options
        )
        logger.info(
            f"Forecasted URL {question.page_url} with MC prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC & DISCRETE QUESTIONS #####################################

    @staticmethod
    def _is_discrete_question(question: NumericQuestion | DateQuestion) -> bool:
        return isinstance(question, DiscreteQuestion) or (
            isinstance(question, NumericQuestion)
            and question.cdf_size is not None
            and question.cdf_size < 201
        )

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        ref_date_str = self._get_effective_now(question).strftime("%Y-%m-%d")
        lens = self._next_forecaster_lens(question)
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        is_discrete = self._is_discrete_question(question)
        discrete_guidance = ""
        if is_discrete:
            nom_lo = (
                question.nominal_lower_bound
                if question.nominal_lower_bound is not None
                else question.lower_bound
            )
            nom_hi = (
                question.nominal_upper_bound
                if question.nominal_upper_bound is not None
                else question.upper_bound
            )
            discrete_guidance = clean_indents(
                f"""
                - DISCRETE QUESTION NOTICE: This is a discrete-valued question with {question.cdf_size} grid points spanning [{nom_lo}, {nom_hi}].
                - Even though the real-world outcome is discrete, you MUST provide strictly increasing values across percentiles 10, 20, 35, 50, 65, 80, and 90 (use fractional decimals such as 1.2, 1.8, 2.5 if needed so no two percentiles have the exact same number and probability mass is smoothly distributed across adjacent discrete outcomes).
                """
            )

        log_scale_guidance = ""
        if question.zero_point is not None:
            log_scale_guidance = (
                f"- LOG-SCALED QUESTION NOTICE: This question uses logarithmic scaling with zero_point={question.zero_point}. "
                f"Every single percentile value MUST be strictly greater than {question.zero_point} (and >= {question.lower_bound} if the lower bound is closed)."
            )

        prompt = clean_indents(
            f"""
            You are a seasoned Superforecaster competing in the Metaculus FutureEval Tournament.
            Your assigned analytical lens for this run:
            **{lens}**

            Question ({'Discrete' if is_discrete else 'Continuous Numeric'}):
            {question.question_text}

            Background:
            {question.background_info}

            Resolution Criteria:
            {question.resolution_criteria}

            Fine Print:
            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Dimensionless / as stated in question"}
            {lower_bound_message}
            {upper_bound_message}
            {discrete_guidance}
            {log_scale_guidance}

            Research Briefing:
            {research}

            Reference Date ("Today"): {ref_date_str}.
            {self._get_conditional_disclaimer_if_necessary(question)}

            Write a rigorous, concise Superforecaster rationale structured into these exact 5 sections:
            1. **Resolution Criteria, Units & Bounds**: Verify the exact resolution source, target units ({question.unit_of_measure or 'inferred'}), time remaining from {ref_date_str}, status quo / latest spot value today, and boundary constraints ([{question.lower_bound}, {question.upper_bound}]).
            2. **Outside View (Historical Distribution & Volatility)**: Note the historical baseline and typical volatility over the remaining horizon.
            3. **Inside View (Forward Consensus & Spot Martingale Principle)**: CRITICAL CALIBRATION RULE — For financial prices/rates (e.g. BTC, Gold, FX), treat the latest spot price as a near-martingale center for Percentile 50 unless a strong verified catalyst dictates otherwise. For scheduled corporate/macro releases (e.g. EPS, CPI, index reconstitutions), center Percentile 50 tightly on the current analyst consensus / historical modal count rather than outdated prior-year figures.
            4. **Counter-Falsification & Tail-Risk Scenarios**: Construct a concrete downside scenario (Percentile 10) and upside scenario (Percentile 90) scaled proportionally to the remaining time window ({ref_date_str} to resolution).
            5. **Calibrated Percentile Table**: Double-check that all values are expressed in the exact requested units, never use scientific notation, and strictly increase from Percentile 10 to Percentile 90.

            At the very end of your response, write your final distribution in this exact format:
            Percentile 10: XX
            Percentile 20: XX
            Percentile 35: XX
            Percentile 50: XX
            Percentile 65: XX
            Percentile 80: XX
            Percentile 90: XX
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    @classmethod
    def _sanitize_numeric_percentiles(
        cls,
        raw_percentiles: Sequence[Percentile | _RawPercentile],
        question: NumericQuestion | DateQuestion,
    ) -> list[Percentile]:
        """
        Guarantee that a list of `Percentile` objects satisfies all `NumericDistribution`
        and Metaculus CDF invariants:
        - Valid percentile heights in (0, 1) strictly increasing by >= 0.01
        - Automatic correction of common 10^3 / 10^6 / 10^9 unit-scale mismatches
        - Respects `zero_point` for log-scaled questions
        - Respects open/closed lower & upper bounds and keeps percentiles within valid range
        - Enforces strict value monotonicity and minimum spread so `.get_cdf()` never
          fails `_check_percentile_spacing` or `_check_distribution_too_tall`.
        """
        is_date = isinstance(question, DateQuestion)
        lo = (
            question.lower_bound.timestamp()
            if is_date
            else float(question.lower_bound)
        )
        hi = (
            question.upper_bound.timestamp()
            if is_date
            else float(question.upper_bound)
        )
        span = hi - lo
        if span <= 0:
            span = max(1.0, abs(lo) * 0.1 + 1.0)

        # 1. Normalize heights and filter NaNs/Infs
        cleaned_pairs: dict[float, float] = {}
        for p in raw_percentiles:
            h = float(p.percentile)
            v = float(p.value)
            if math.isnan(h) or math.isnan(v) or math.isinf(h) or math.isinf(v):
                continue
            if h > 1.0 and h <= 100.0:
                h = h / 100.0
            h = round(max(0.01, min(0.99, h)), 4)
            cleaned_pairs[h] = v

        if len(cleaned_pairs) < 2:
            default_heights = [0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90]
            cleaned_pairs = {
                h: lo + span * (0.15 + 0.70 * h) for h in default_heights
            }

        sorted_heights = sorted(cleaned_pairs.keys())
        # Ensure adjacent heights differ by at least 0.01
        filtered_heights: list[float] = [sorted_heights[0]]
        for h in sorted_heights[1:]:
            if h - filtered_heights[-1] >= 0.01:
                filtered_heights.append(h)
        if len(filtered_heights) < 2:
            filtered_heights = [0.10, 0.25, 0.50, 0.75, 0.90]
            cleaned_pairs = {
                h: lo + span * (0.15 + 0.70 * h) for h in filtered_heights
            }

        values = [cleaned_pairs[h] for h in filtered_heights]

        # 2. Automatic unit-scale mismatch recovery (for numeric non-date questions)
        if not is_date:
            med_val = float(np.median(values))
            if med_val < lo - 1.5 * span or med_val > hi + 1.5 * span:
                for factor in (
                    1e-9,
                    1e-6,
                    1e-3,
                    1e-2,
                    1e2,
                    1e3,
                    1e6,
                    1e9,
                ):
                    scaled_med = med_val * factor
                    if lo <= scaled_med <= hi:
                        logger.warning(
                            f"Auto-rescaling numeric percentiles by factor {factor:g} "
                            f"to match question unit bounds [{lo}, {hi}]."
                        )
                        values = [v * factor for v in values]
                        break

        # 3. Sort values monotonically
        values = sorted(values)

        # 4. Enforce log-scale zero_point and open/closed bound constraints
        zero_pt = getattr(question, "zero_point", None)
        closed_buffer = 1.0 if span > 100 else 0.012 * span

        if not question.open_lower_bound:
            min_allowed = lo + closed_buffer * 1.05
        else:
            min_allowed = lo - 0.80 * span

        if zero_pt is not None:
            zp_floor = float(zero_pt) + max(1e-6, (lo - float(zero_pt)) * 0.05)
            min_allowed = max(min_allowed, zp_floor)

        if not question.open_upper_bound:
            max_allowed = hi - closed_buffer * 1.05
        else:
            max_allowed = hi + 0.80 * span

        if min_allowed >= max_allowed:
            min_allowed = lo + 0.02 * span
            max_allowed = hi - 0.02 * span

        values = [max(min_allowed, min(max_allowed, v)) for v in values]

        # Ensure at least half of the percentiles lie inside [lo + 0.02*span, hi - 0.02*span]
        in_bounds_lo = lo + 0.02 * span
        in_bounds_hi = hi - 0.02 * span
        in_bounds_count = sum(
            1 for v in values if in_bounds_lo <= v <= in_bounds_hi
        )
        if in_bounds_count < max(2, len(values) // 2):
            # Pull extreme out-of-bounds distribution smoothly into the valid range
            values = [
                0.75 * max(in_bounds_lo, min(in_bounds_hi, v))
                + 0.25 * (lo + span * h)
                for h, v in zip(filtered_heights, values)
            ]

        # 5. Enforce minimum total spread and strict per-step spacing
        cdf_size = getattr(question, "cdf_size", None) or 201
        min_total_spread = max(
            span * 0.035,
            (span / max(1, cdf_size - 1)) * 2.2,
        )
        current_spread = values[-1] - values[0]
        if current_spread < min_total_spread:
            center = float(np.median(values))
            center = max(
                min_allowed + 0.5 * min_total_spread,
                min(max_allowed - 0.5 * min_total_spread, center),
            )
            h_min, h_max = filtered_heights[0], filtered_heights[-1]
            h_span = max(0.1, h_max - h_min)
            values = [
                center
                + ((h - 0.5 * (h_min + h_max)) / h_span) * min_total_spread
                for h in filtered_heights
            ]

        # Guarantee strict step increase between consecutive values
        n_pts = len(values)
        min_step = max(span * 0.004, min_total_spread / max(2, n_pts * 2))
        for i in range(1, n_pts):
            if values[i] <= values[i - 1] + min_step:
                values[i] = values[i - 1] + min_step

        # If pushing values up exceeded max_allowed, rescale back into [min_allowed, max_allowed]
        if values[-1] > max_allowed:
            v_lo = max(min_allowed, values[0])
            v_hi = values[-1]
            target_hi = max_allowed
            target_lo = min(
                v_lo, target_hi - max(min_total_spread, min_step * n_pts)
            )
            target_lo = max(min_allowed, target_lo)
            if v_hi > v_lo:
                values = [
                    target_lo
                    + (v - v_lo) / (v_hi - v_lo) * (target_hi - target_lo)
                    for v in values
                ]
            else:
                values = np.linspace(target_lo, target_hi, n_pts).tolist()

        candidate = [
            Percentile(percentile=h, value=float(v))
            for h, v in zip(filtered_heights, values)
        ]

        # 6. Verify against NumericDistribution.from_question & .get_cdf()
        # If concentration is still too tall (e.g. small discrete grid), blend gradually with a wider prior
        for blend in (0.0, 0.15, 0.35, 0.60, 1.0):
            if blend > 0:
                blended_vals = [
                    (1.0 - blend) * v + blend * (lo + span * (0.08 + 0.84 * h))
                    for h, v in zip(filtered_heights, values)
                ]
                candidate = [
                    Percentile(percentile=h, value=float(bv))
                    for h, bv in zip(filtered_heights, blended_vals)
                ]
            try:
                dist = NumericDistribution.from_question(candidate, question)
                dist.get_cdf()
                return dist.declared_percentiles
            except Exception as cdf_err:
                logger.debug(
                    f"CDF validation blend={blend} adjusted due to: {cdf_err}"
                )

        return candidate

    @staticmethod
    def _regex_extract_numeric_percentiles(text: str) -> list[Percentile]:
        matches = re.findall(
            r"Percentile\s+(\d{1,2}(?:\.\d+)?)\s*:\s*([+-]?\d[\d,]*(?:\.\d+)?)",
            text[-2000:],
            flags=re.IGNORECASE,
        )
        extracted: list[Percentile] = []
        for p_str, val_str in matches:
            try:
                p_val = float(p_str) / 100.0
                v_val = float(val_str.replace(",", ""))
                if 0.0 < p_val < 1.0:
                    extracted.append(Percentile(percentile=p_val, value=v_val))
            except ValueError:
                continue
        return extracted

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = self._sanitize_markdown_headings(
            await self.get_llm("default", "llm").invoke(prompt)
        )
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning[:400]}...")

        percentile_list = self._regex_extract_numeric_percentiles(reasoning)
        if len(percentile_list) < 5:
            parsing_instructions = clean_indents(
                f"""
                The text given to you is a forecast distribution for the numeric question: "{question.question_text}".
                {self._create_single_distribution_parsing_message(question)}
                - Parse values in the exact units requested: {question.unit_of_measure}.
                - Question range is [{question.lower_bound}, {question.upper_bound}] {question.unit_of_measure}.
                - Convert any scientific notation or unit words (million/billion) into standard numbers matching the question's units.
                """
            )
            try:
                raw_pcts: list[_RawPercentile] = await structure_output(
                    reasoning,
                    list[_RawPercentile],
                    model=self.get_llm("parser", "llm"),
                    additional_instructions=parsing_instructions,
                    num_validation_samples=self._structure_output_validation_samples,
                    allowed_tries=2,
                )
                percentile_list = raw_pcts  # type: ignore[assignment]
            except Exception as first_err:
                logger.warning(
                    f"Numeric initial parse failed on {question.page_url}, triggering repair retry: {first_err}"
                )
                repair_prompt = clean_indents(
                    f"""
                    Extract the final numeric percentiles (10, 20, 35, 50, 65, 80, 90) for the question:
                    "{question.question_text}" (Units: {question.unit_of_measure}, Bounds: [{question.lower_bound}, {question.upper_bound}]).
                    Ensure values strictly increase and match the units.

                    Forecaster text tail:
                    {reasoning[-2000:]}
                    """
                )
                try:
                    repaired_pcts: list[_RawPercentile] = await structure_output(
                        repair_prompt,
                        list[_RawPercentile],
                        model=self.get_llm("parser", "llm"),
                        additional_instructions=parsing_instructions,
                        num_validation_samples=1,
                        allowed_tries=2,
                    )
                    percentile_list = repaired_pcts  # type: ignore[assignment]
                except Exception as second_err:
                    logger.error(
                        f"Numeric repair retry failed on {question.page_url}, using sanitized prior fallback: {second_err}"
                    )
                    percentile_list = []

        sanitized_percentiles = self._sanitize_numeric_percentiles(
            percentile_list, question
        )
        prediction = NumericDistribution.from_question(
            sanitized_percentiles, question
        )
        logger.info(
            f"Forecasted URL {question.page_url} with numeric percentiles: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        ref_date_str = self._get_effective_now(question).strftime("%Y-%m-%d")
        lens = self._next_forecaster_lens(question)
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a seasoned Superforecaster competing in the Metaculus FutureEval Tournament.
            Your assigned analytical lens for this run:
            **{lens}**

            Date Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution Criteria:
            {question.resolution_criteria}

            Fine Print:
            {question.fine_print}

            Research Briefing:
            {research}

            Reference Date ("Today"): {ref_date_str}.
            {lower_bound_message}
            {upper_bound_message}
            {self._get_conditional_disclaimer_if_necessary(question)}

            Write a rigorous, concise Superforecaster rationale structured into these exact 5 sections:
            1. **Resolution Criteria & Timeline Bounds**: Identify the exact trigger event, authoritative source, and date bounds ([{question.lower_bound.date().isoformat()}, {question.upper_bound.date().isoformat()}]).
            2. **Outside View (Historical Pacing & Base Rate)**: Estimate typical durations / historical pacing for comparable milestones.
            3. **Inside View (Current Progress & Milestones)**: Evaluate recent progress, roadmap commitments, and bottlenecks as of {ref_date_str}.
            4. **Counter-Falsification & Early/Late Scenarios**: Describe an accelerated scenario (Percentile 10) and a delayed/slippage scenario (Percentile 90).
            5. **Calibrated Date Percentiles**: Ensure all dates use strict `YYYY-MM-DD` format and progress in chronological order from Percentile 10 to Percentile 90.

            At the very end of your response, write your final answer in this exact format:
            Percentile 10: YYYY-MM-DD
            Percentile 20: YYYY-MM-DD
            Percentile 35: YYYY-MM-DD
            Percentile 50: YYYY-MM-DD
            Percentile 65: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD
            """
        )
        return await self._date_prompt_to_forecast(question, prompt)

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = self._sanitize_markdown_headings(
            await self.get_llm("default", "llm").invoke(prompt)
        )
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning[:400]}...")

        parsing_instructions = clean_indents(
            f"""
            The text given to you is a forecast distribution for the date question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            - Question date bounds: {question.lower_bound.date().isoformat()} to {question.upper_bound.date().isoformat()}.
            - Format dates as valid YYYY-MM-DD strings in strictly increasing chronological order.
            """
        )
        percentile_list: list[Percentile] = []
        try:
            date_percentile_list: list[DatePercentile] = await structure_output(
                reasoning,
                list[DatePercentile],
                model=self.get_llm("parser", "llm"),
                additional_instructions=parsing_instructions,
                num_validation_samples=self._structure_output_validation_samples,
                allowed_tries=2,
            )
            percentile_list = [
                Percentile(
                    percentile=p.percentile,
                    value=p.value.timestamp(),
                )
                for p in date_percentile_list
            ]
        except Exception as err:
            logger.warning(
                f"Date initial parse failed on {question.page_url}, running repair retry: {err}"
            )
            repair_prompt = clean_indents(
                f"""
                Extract the final date percentiles (10, 20, 35, 50, 65, 80, 90) in YYYY-MM-DD format for:
                "{question.question_text}" (Bounds: {question.lower_bound.date().isoformat()} to {question.upper_bound.date().isoformat()}).
                Forecaster text tail:
                {reasoning[-2000:]}
                """
            )
            try:
                repaired_dates: list[DatePercentile] = await structure_output(
                    repair_prompt,
                    list[DatePercentile],
                    model=self.get_llm("parser", "llm"),
                    additional_instructions=parsing_instructions,
                    num_validation_samples=1,
                    allowed_tries=2,
                )
                percentile_list = [
                    Percentile(
                        percentile=p.percentile,
                        value=p.value.timestamp(),
                    )
                    for p in repaired_dates
                ]
            except Exception as second_err:
                logger.error(
                    f"Date repair retry failed on {question.page_url}, using sanitized prior fallback: {second_err}"
                )
                percentile_list = []

        sanitized_percentiles = self._sanitize_numeric_percentiles(
            percentile_list, question
        )
        prediction = NumericDistribution.from_question(
            sanitized_percentiles, question
        )
        logger.info(
            f"Forecasted URL {question.page_url} with date percentiles: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### AGGREGATION & CALIBRATION #####################################

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        if not predictions:
            raise ValueError("Cannot aggregate empty list of predictions")

        # 1. Binary Questions: 50% Median + 50% Log-Odds (Logit) Mean + [0.02, 0.98] Clamping
        if isinstance(question, BinaryQuestion):
            float_preds = [
                max(0.005, min(0.995, float(p)))  # type: ignore[arg-type]
                for p in predictions
            ]
            median_prob = float(np.median(float_preds))
            logits = [math.log(p / (1.0 - p)) for p in float_preds]
            mean_logit = float(np.mean(logits))
            logit_prob = 1.0 / (1.0 + math.exp(-mean_logit))

            # Hybrid pool: 60% median + 40% log-odds mean for strong outlier resistance
            pooled_prob = 0.60 * median_prob + 0.40 * logit_prob

            # Gentle uncertainty shrinkage when forecasters strongly disagree (high std dev)
            if len(float_preds) >= 2:
                spread = float(np.std(float_preds))
                if spread > 0.22:
                    shrink_weight = min(0.10, (spread - 0.22) * 0.35)
                    pooled_prob = (
                        1.0 - shrink_weight
                    ) * pooled_prob + shrink_weight * 0.50

            calibrated_prob = round(
                max(self.binary_min_prob, min(self.binary_max_prob, pooled_prob)),
                4,
            )
            logger.info(
                f"Aggregated Binary {question.page_url}: samples={[round(x, 4) for x in float_preds]} "
                f"-> median={median_prob:.4f}, logit_pool={logit_prob:.4f}, final={calibrated_prob:.4f}"
            )
            return calibrated_prob

        # 2. Multiple Choice Questions: Component-wise Median (70%) + Mean (30%) Pool with Exact Sum-to-1 Normalization
        if isinstance(question, MultipleChoiceQuestion):
            mc_preds: list[PredictedOptionList] = [
                self._sanitize_multiple_choice_options(
                    p.predicted_options, question.options  # type: ignore[union-attr]
                )
                for p in predictions
            ]
            num_opts = len(question.options)
            pooled_raw: list[_RawOptionProbability] = []
            for opt_name in question.options:
                opt_probs = [
                    max(0.002, min(0.998, opt.probability))
                    for plist in mc_preds
                    for opt in plist.predicted_options
                    if opt.option_name == opt_name
                ]
                if not opt_probs:
                    avg_p = 1.0 / max(1, num_opts)
                else:
                    med_p = float(np.median(opt_probs))
                    arith_mean = float(np.mean(opt_probs))
                    avg_p = 0.70 * med_p + 0.30 * arith_mean
                pooled_raw.append(
                    _RawOptionProbability(option_name=opt_name, probability=avg_p)
                )
            return self._sanitize_multiple_choice_options(
                pooled_raw, question.options
            )

        # 3. Numeric, Discrete & Date Questions: Median CDF + Post-Aggregation Sanitization
        if isinstance(question, (NumericQuestion, DateQuestion)):
            report_type = DataOrganizer.get_report_type_for_question_type(
                type(question)
            )
            aggregated: NumericDistribution = (
                await report_type.aggregate_predictions(predictions, question)  # type: ignore[assignment]
            )
            try:
                aggregated.get_cdf()
                return aggregated
            except Exception as agg_err:
                logger.warning(
                    f"Post-aggregation CDF needed sanitization on {question.page_url}: {agg_err}"
                )
                rep_percentiles = aggregated.get_percentiles_at_target_heights(
                    [0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90]
                )
                clean_p = self._sanitize_numeric_percentiles(
                    rep_percentiles, question
                )
                return NumericDistribution.from_question(clean_p, question)

        return await super()._aggregate_predictions(predictions, question)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure} (open upper bound)."
        else:
            upper_bound_message = f"The outcome CANNOT be higher than {upper_bound_number} {unit_of_measure} (closed upper bound)."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure} (open lower bound)."
        else:
            lower_bound_message = f"The outcome CANNOT be lower than {lower_bound_number} {unit_of_measure} (closed lower bound)."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(
                    previous_forecast
                )  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(
            research, info, question_type
        )
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


FutureEvalBot2027 = FallTemplateBot2026


def write_markdown_step_summary(
    forecast_reports: Sequence[ForecastReport | BaseException],
    summary_path: str,
    will_publish: bool,
) -> None:
    """
    Write a clean Markdown table of forecasted questions, predictions, and estimated
    costs (for GitHub Actions Step Summary or local inspection).
    """
    lines = [
        "## 🤖 Metaculus Forecasting Bot Run Summary",
        f"- **Publish Mode**: `{'Published to Metaculus' if will_publish else 'Dry Run (Not Published)'}`",
        f"- **Timestamp (UTC)**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        "",
        "| Post ID | Type | Question | Final Prediction | Cost (Est.) | Time (min) | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    total_cost = 0.0
    for item in forecast_reports:
        if isinstance(item, ForecastReport):
            q = item.question
            post_id = getattr(q, "id_of_post", None) or getattr(
                q, "id_of_question", "N/A"
            )
            q_type = type(q).__name__.replace("Question", "")
            title = (q.question_text or "").replace("|", "\\|")
            if len(title) > 70:
                title = title[:67] + "..."
            report_type = DataOrganizer.get_report_type_for_question_type(type(q))
            try:
                readable_pred = report_type.make_readable_prediction(
                    item.prediction
                ).replace("\n", " ")
            except Exception:
                readable_pred = str(item.prediction)
            if len(readable_pred) > 80:
                readable_pred = readable_pred[:77] + "..."
            cost = float(item.price_estimate or 0.0)
            total_cost += cost
            mins = float(item.minutes_taken or 0.0)
            status = (
                f"✅ OK ({len(item.errors)} minor warnings)"
                if item.errors
                else "✅ OK"
            )
            lines.append(
                f"| [{post_id}]({q.page_url}) | {q_type} | {title} | `{readable_pred}` | ${cost:.4f} | {mins:.2f} | {status} |"
            )
        else:
            err_msg = str(item).replace("|", "\\|").replace("\n", " ")[:100]
            lines.append(
                f"| N/A | Error | - | - | $0.0000 | - | ❌ `{type(item).__name__}: {err_msg}` |"
            )

    lines.append("")
    lines.append(f"**Total Estimated Cost**: `${total_cost:.4f}`")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the upgraded forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=[
            "tournament",
            "metaculus_cup",
            "test_questions",
            "check_connectivity",
        ],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    parser.add_argument(
        "--tournament-id",
        type=str,
        default=None,
        help="Optional explicit tournament ID(s), comma-separated (default in tournament mode: 'minibench')",
    )
    parser.add_argument(
        "--seasonal-tournament-id",
        type=str,
        default=None,
        help="Optional 2027 Spring FutureEval main tournament ID/slug to run alongside minibench",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Maximum number of questions to forecast in a single run (default: 10)",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        default=False,
        help="Explicitly allow publishing predictions to Metaculus (defaults to False for safety)",
    )
    parser.add_argument(
        "--summary-file",
        type=str,
        default=None,
        help="Optional file path to write Markdown run summary table",
    )
    args = parser.parse_args()
    run_mode: Literal[
        "tournament", "metaculus_cup", "test_questions", "check_connectivity"
    ] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = bool(
        args.publish
        or os.getenv("PUBLISH_TO_METACULUS", "").strip().lower() == "true"
    )
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms=build_default_llms(),
        max_questions_per_run=args.max_questions,
    )

    if run_mode == "check_connectivity":
        async def _verify_connectivity() -> None:
            fast_llm = template_bot.get_llm("summarizer", "llm")
            pro_llm = template_bot.get_llm("default", "llm")
            print(f"🔍 Testing lightweight model: {fast_llm.model}")
            fast_resp = await fast_llm.invoke("Reply with exactly: FLASH_OK")
            print(f"✅ {fast_llm.model} -> {fast_resp.strip()}")
            print(f"🔍 Testing reasoning model: {pro_llm.model}")
            pro_resp = await pro_llm.invoke("Reply with exactly: PRO_OK")
            print(f"✅ {pro_llm.model} -> {pro_resp.strip()}")

        asyncio.run(_verify_connectivity())
        raise SystemExit(0)

    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/minibench/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    client = MetaculusClient()
    explicit_tid = (
        args.tournament_id or os.getenv("TOURNAMENT_ID", "").strip()
    )
    seasonal_tid = (
        args.seasonal_tournament_id
        or os.getenv("SEASONAL_TOURNAMENT_ID", "").strip()
    )

    def _parse_tid(raw: str) -> int | str:
        return int(raw) if raw.isdigit() else raw

    if explicit_tid:
        if run_mode in ("metaculus_cup", "test_questions"):
            template_bot.skip_previously_forecasted_questions = False
        target_tids = [
            _parse_tid(t.strip())
            for t in explicit_tid.split(",")
            if t.strip()
        ]
        if seasonal_tid and _parse_tid(seasonal_tid) not in target_tids:
            target_tids.append(_parse_tid(seasonal_tid))
        forecast_reports = []
        for tid_val in target_tids:
            logger.info(f"Running forecast on tournament: {tid_val}")
            forecast_reports.extend(
                asyncio.run(
                    template_bot.forecast_on_tournament(
                        tid_val, return_exceptions=True
                    )
                )
            )
    elif run_mode == "tournament":
        # Default primary target: MiniBench ("minibench").
        # When 2027 Spring FutureEval ($50k Main Tournament) opens, set SEASONAL_TOURNAMENT_ID
        # (in .env or GitHub Actions Variables/Workflow) to run on both automatically.
        target_tids = [client.CURRENT_MINIBENCH_ID]
        if seasonal_tid:
            target_tids.insert(0, _parse_tid(seasonal_tid))
        forecast_reports = []
        for tid_val in target_tids:
            logger.info(f"Running forecast on tournament: {tid_val}")
            forecast_reports.extend(
                asyncio.run(
                    template_bot.forecast_on_tournament(
                        tid_val, return_exceptions=True
                    )
                )
            )
    elif run_mode == "metaculus_cup":
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    if args.summary_file:
        write_markdown_step_summary(
            forecast_reports, args.summary_file, will_publish=publish_to_metaculus
        )

    template_bot.log_report_summary(forecast_reports, raise_errors=False)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
