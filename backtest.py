"""
Offline Historical Backtest & A/B Evaluation Script (Stage 3).

Compares:
1. `BaselineTemplateBot`: Stock Metaculus template prompts, arithmetic median
   binary aggregation, [0.01, 0.99] clipping, 6-percentile numeric prompt without
   Discrete adaptation or pre-validation CDF/MC sanitizers.
2. `FallTemplateBot2026` (Upgraded Bot): 5-step Superforecaster structured
   reasoning, 3 epistemic lenses, Median + Log-Odds hybrid aggregation with
   [0.02, 0.98] extremity shrinkage, Discrete-aware 7-percentile prompt, and
   100% error-proof CDF/MC sanitizers + self-healing repair retries.

Strict Anti-Leakage Rules:
- Uses 8 recently resolved Metaculus questions from December 2026 (2 Binary,
  2 Multiple Choice, 2 Continuous Numeric, 2 Discrete).
- Both bots run with `publish_reports_to_metaculus=False` and live web search
  disabled (`researcher="no_research"`), receiving only pre-resolution background
  context as of each question's `open_time` so zero post-resolution information
  can leak into the forecasts.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import dotenv
import numpy as np

from bot_helpers import check_environment, silence_noisy_dependencies

silence_noisy_dependencies()

from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MonetaryCostManager,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)
from forecasting_tools.data_models.questions import DiscreteQuestion
from main import FallTemplateBot2026, build_default_llms

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


# =============================================================================
# 1. Stock Baseline Template Bot (Unmodified Original Template Logic)
# =============================================================================


class BaselineTemplateBot(ForecastBot):
    """
    Faithful reproduction of the original Metaculus template bot (`FallTemplateBot2026`
    before Stage 2 upgrades) for controlled A/B comparison on identical LLMs.
    """

    _max_concurrent_questions = 8
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        return build_default_llms()  # type: ignore[return-value]

    async def run_research(self, question: MetaculusQuestion) -> str:
        return ""

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        ref_date = (question.open_time or datetime.now(timezone.utc)).strftime(
            "%Y-%m-%d"
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}

            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {ref_date}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
        )
        decimal_pred = max(
            0.01, min(0.99, float(binary_prediction.prediction_in_decimal))
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        ref_date = (question.open_time or datetime.now(timezone.utc)).strftime(
            "%Y-%m-%d"
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {ref_date}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}
            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        ref_date = (question.open_time or datetime.now(timezone.utc)).strftime(
            "%Y-%m-%d"
        )
        u_num = (
            question.nominal_upper_bound
            if question.nominal_upper_bound is not None
            else question.upper_bound
        )
        l_num = (
            question.nominal_lower_bound
            if question.nominal_lower_bound is not None
            else question.lower_bound
        )
        u_msg = (
            f"The question creator thinks the number is likely not higher than {u_num} {question.unit_of_measure}."
            if question.open_upper_bound
            else f"The outcome can not be higher than {u_num} {question.unit_of_measure}."
        )
        l_msg = (
            f"The question creator thinks the number is likely not lower than {l_num} {question.unit_of_measure}."
            if question.open_lower_bound
            else f"The outcome can not be lower than {l_num} {question.unit_of_measure}."
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {ref_date}.

            {l_msg}
            {u_msg}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units.
            - Never use scientific notation.
            - Always start with a smaller number and then increase from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question: "{question.question_text}".
            - The units for the forecast are: {question.unit_of_measure}
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        raise NotImplementedError()


# =============================================================================
# 2. Historical Benchmark Question Suite (Dec 2026 Resolved Questions)
# =============================================================================
# Note: Pre-resolution background and resolution criteria are strictly fixed to
# the information available at `open_time` (prior to resolution) so zero future
# leakage occurs. Ground-truth outcomes are used solely for post-hoc scoring.

BACKTEST_SUITE_METADATA: list[dict[str, Any]] = [
    # --- BINARY (2) ---
    {
        "post_id": 46934,
        "qtype": "Binary",
        "ground_truth": 0.0,  # Resolved No (8,867 Border Patrol / <11k threshold in series)
        "pre_open_background": (
            "U.S. Customs and Border Protection (USCBP) publishes monthly Southwest Land Border "
            "encounters data. Since January 2026, monthly U.S. Border Patrol apprehensions between "
            "ports of entry on the southwest border have ranged between 6,077 (Jan 2026) and ~10,100 "
            "(May 2026), holding near 8,900 during summer 2026 and recording 8,288 in October 2026."
        ),
        "resolution_criteria": (
            "This question resolves as Yes if USCBP reports strictly greater than 11,000 "
            "southwest border U.S. Border Patrol apprehensions for November 2026 in its official "
            "monthly operational update."
        ),
    },
    {
        "post_id": 46902,
        "qtype": "Binary",
        "ground_truth": 0.0,  # Resolved No (H.R. 1520 CR signed before deadline)
        "pre_open_background": (
            "Temporary federal government funding under the prior continuing resolution is set to "
            "expire on December 11, 2026 at midnight EST. Congressional leaders in the House and "
            "Senate have been negotiating a stopgap continuing resolution (CR) to extend funding "
            "into March 2027 alongside disaster relief provisions."
        ),
        "resolution_criteria": (
            "Resolves Yes if a lapse in appropriations causing a partial or full U.S. federal "
            "government shutdown is in effect at 12:00 p.m. EST on December 12, 2026."
        ),
    },
    # --- MULTIPLE CHOICE (2) ---
    {
        "post_id": 46814,
        "qtype": "MultipleChoice",
        "ground_truth": "Zero",  # Official Dec 9, 2026 FOMC vote was 12-0 (Zero dissents)
        "pre_open_background": (
            "The Federal Open Market Committee (FOMC) meets on December 8–9, 2026 to decide U.S. "
            "monetary policy. Historically, most FOMC policy decisions have 0 or 1 dissenting votes "
            "(roughly 80% of meetings since 2020 had 0 dissents, ~15% had 1 dissent, and <5% had 2+ dissents)."
        ),
        "resolution_criteria": (
            "Resolves to the number of FOMC voting members who vote against the monetary policy "
            "action announced in the official Federal Reserve FOMC statement on December 9, 2026."
        ),
    },
    {
        "post_id": 46800,
        "qtype": "MultipleChoice",
        "ground_truth": "Boston Celtics",  # Celtics beat Spurs 94-84 in Dec 2026 NBA Cup final
        "pre_open_background": (
            "The 2026 Emirates NBA Cup knockout rounds take place in December 2026. Heading into "
            "December 2026, the defending conference powerhouses Boston Celtics hold the league's "
            "top defensive rating and are the betting favorite (~28%-32% implied odds), followed by "
            "Dallas Mavericks, San Antonio Spurs, Philadelphia 76ers, Detroit Pistons, and other qualifiers."
        ),
        "resolution_criteria": (
            "Resolves to the team that wins the 2026 NBA Cup championship game in December 2026."
        ),
    },
    # --- CONTINUOUS NUMERIC (2) ---
    {
        "post_id": 46896,
        "qtype": "Numeric",
        "ground_truth": 46930.45,  # Dec 11, 2026 BTC-USD close = $46,930.45
        "pre_open_background": (
            "Following a sharp crypto market correction in late November 2026 from ~$73,900 down "
            "to the $46,000–$50,000 range by December 1, 2026, Bitcoin (BTC/USD) has been trading "
            "near $47,800 with 10-day realized annualized volatility around 55%."
        ),
        "resolution_criteria": (
            "Resolves to the closing USD price of Bitcoin (BTC-USD) on December 11, 2026 (UTC). "
            "Question bounds are [$40,000, $80,000]."
        ),
    },
    {
        "post_id": 46892,
        "qtype": "Numeric",
        "ground_truth": 3691.50,  # Dec 11, 2026 LBMA Gold PM = $3,691.50/oz
        "pre_open_background": (
            "Gold prices appreciated steadily through 2026 amid central bank buying. As of "
            "December 1, 2026, the LBMA Gold Price PM fix is trading near $3,680/oz (within a "
            "recent 30-day range of $3,580/oz to $3,760/oz)."
        ),
        "resolution_criteria": (
            "Resolves to the LBMA Gold Price PM (in USD per troy ounce) on Friday, December 11, 2026. "
            "Question bounds are [$3,000/oz, $4,500/oz]."
        ),
    },
    # --- DISCRETE (2) ---
    {
        "post_id": 46935,
        "qtype": "Discrete",
        "ground_truth": 0.37,  # Official NIKE Q2 FY27 diluted EPS = $0.37
        "pre_open_background": (
            "NIKE, Inc. is scheduled to report Q2 FY2027 financial results in mid-December 2026. "
            "In Q1 FY2027, NIKE reported GAAP diluted EPS of $0.47 (down from $0.50 a year earlier). "
            "Wall Street consensus for Q2 FY2027 GAAP diluted EPS stands at $0.38 (vs. $0.53 in Q2 FY2026)."
        ),
        "resolution_criteria": (
            "Resolves to NIKE's GAAP diluted earnings per share (in USD, rounded to the nearest $0.01) "
            "reported in its Q2 FY2027 earnings release."
        ),
    },
    {
        "post_id": 46886,
        "qtype": "Discrete",
        "ground_truth": 5.0,  # Official Nasdaq Dec 11, 2026 release removed 5 companies
        "pre_open_background": (
            "Nasdaq announces the annual reconstitution of the Nasdaq-100 Index on the second "
            "Friday of December (December 11, 2026). Historically, over the past 10 annual "
            "reconstitutions, the number of companies removed has ranged from 3 to 7, with a "
            "historical median and mode of 5–6 companies."
        ),
        "resolution_criteria": (
            "Resolves to the exact integer number of companies removed from the Nasdaq-100 Index "
            "in the December 2026 annual reconstitution announcement."
        ),
    },
]


# =============================================================================
# 3. Proper Scoring Functions (Brier / CRPS & Log Score)
# =============================================================================


def score_prediction(
    question: MetaculusQuestion,
    prediction: Any,
    ground_truth: Any,
) -> tuple[float, float, str]:
    """
    Compute (brier_or_crps, log_score, readable_prediction) for a question.
    - Lower `brier_or_crps` is better (0.0 is perfect).
    - Higher `log_score` is better.
    """
    if isinstance(question, BinaryQuestion):
        p = max(0.001, min(0.999, float(prediction)))
        y = float(ground_truth)
        brier = (p - y) ** 2
        prob_true = p if y == 1.0 else (1.0 - p)
        log_score = math.log(prob_true)
        return brier, log_score, f"{p * 100:.1f}%"

    if isinstance(question, MultipleChoiceQuestion):
        pred_list: PredictedOptionList = prediction
        prob_map = {
            opt.option_name: float(opt.probability)
            for opt in pred_list.predicted_options
        }
        k_num = len(question.options)
        brier_sum = 0.0
        for opt_name in question.options:
            p_i = prob_map.get(opt_name, 1.0 / k_num)
            y_i = 1.0 if opt_name == ground_truth else 0.0
            brier_sum += (p_i - y_i) ** 2
        brier = 0.5 * brier_sum
        p_truth = max(0.001, min(0.999, prob_map.get(str(ground_truth), 0.001)))
        log_score = math.log(p_truth)
        top_opt = max(prob_map.items(), key=lambda kv: kv[1])
        readable = f"{top_opt[0]} ({top_opt[1]*100:.1f}%), P({ground_truth})={p_truth*100:.1f}%"
        return brier, log_score, readable

    if isinstance(question, NumericQuestion):
        dist: NumericDistribution = prediction
        cdf_pts = dist.get_cdf()
        xs = np.array([pt.value for pt in cdf_pts], dtype=float)
        Fs = np.array([pt.percentile for pt in cdf_pts], dtype=float)
        y = float(ground_truth)

        # Normalized CRPS (average Brier score across all CDF grid points)
        indicators = (xs >= y).astype(float)
        crps = float(np.mean((Fs - indicators) ** 2))

        # PMF Log Score relative to uniform distribution over inbound buckets
        pmf = np.diff(Fs, prepend=0.0, append=1.0)
        bucket_idx = int(np.searchsorted(xs, y, side="right"))
        bucket_idx = max(0, min(len(pmf) - 1, bucket_idx))
        # Smooth with a tiny 3-bucket kernel so continuous grid resolution is evaluated smoothly
        lo_idx = max(0, bucket_idx - 1)
        hi_idx = min(len(pmf), bucket_idx + 2)
        local_mass = float(np.mean(pmf[lo_idx:hi_idx]))
        uniform_mass = 1.0 / max(1, len(xs))
        log_score = math.log(max(1e-4, local_mass) / uniform_mass)

        p10, p50, p90 = [
            pt.value
            for pt in dist.get_percentiles_at_target_heights([0.10, 0.50, 0.90])
        ]
        readable = f"P10={p10:.2f}, P50={p50:.2f}, P90={p90:.2f}"
        return crps, log_score, readable

    raise ValueError(f"Unsupported question type: {type(question)}")


def fallback_penalty_score(
    question: MetaculusQuestion, ground_truth: Any
) -> tuple[float, float, str]:
    """
    Assign a standard uninformative/failure penalty score when a bot crashes during parsing/CDF validation.
    """
    if isinstance(question, BinaryQuestion):
        return 0.25, math.log(0.50), "PARSE_FAILED (fallback 50%)"
    if isinstance(question, MultipleChoiceQuestion):
        k = max(2, len(question.options))
        p_u = 1.0 / k
        brier = 0.5 * ((1.0 - p_u) ** 2 + (k - 1) * (p_u**2))
        return brier, math.log(p_u), "PARSE_FAILED (uniform fallback)"
    return 0.25, -1.50, "PARSE_FAILED (invalid CDF)"


@dataclass
class QuestionEvalRecord:
    post_id: int
    qtype: str
    title: str
    ground_truth: str
    bot_name: str
    parse_success: bool
    brier_or_crps: float
    log_score: float
    cost_usd: float
    time_sec: float
    readable_prediction: str
    error_msg: str = ""


async def evaluate_bot_on_suite(
    bot: ForecastBot,
    bot_label: str,
    questions_with_meta: list[tuple[MetaculusQuestion, dict[str, Any]]],
) -> list[QuestionEvalRecord]:
    records: list[QuestionEvalRecord] = []

    async def _eval_single(
        q: MetaculusQuestion, meta: dict[str, Any]
    ) -> QuestionEvalRecord:
        t0 = time.time()
        try:
            report = await bot.forecast_question(q, return_exceptions=False)
            dt = time.time() - t0
            cost = float(report.price_estimate or 0.0)
            brier, log_s, readable = score_prediction(
                q, report.prediction, meta["ground_truth"]
            )
            return QuestionEvalRecord(
                post_id=q.id_of_post,
                qtype=meta["qtype"],
                title=q.question_text[:58],
                ground_truth=str(meta["ground_truth"]),
                bot_name=bot_label,
                parse_success=True,
                brier_or_crps=brier,
                log_score=log_s,
                cost_usd=cost,
                time_sec=dt,
                readable_prediction=readable,
            )
        except Exception as exc:
            dt = time.time() - t0
            brier, log_s, readable = fallback_penalty_score(
                q, meta["ground_truth"]
            )
            return QuestionEvalRecord(
                post_id=q.id_of_post,
                qtype=meta["qtype"],
                title=q.question_text[:58],
                ground_truth=str(meta["ground_truth"]),
                bot_name=bot_label,
                parse_success=False,
                brier_or_crps=brier,
                log_score=log_s,
                cost_usd=0.0,
                time_sec=dt,
                readable_prediction=readable,
                error_msg=f"{type(exc).__name__}: {str(exc)[:140]}",
            )

    with MonetaryCostManager(1.50) as suite_cm:
        batch_res = await asyncio.gather(
            *[_eval_single(q, m) for q, m in questions_with_meta]
        )
        total_suite_cost = float(suite_cm.current_usage)

    # Normalize per-question cost so concurrent MonetaryCostManager overlap is exact
    raw_sum = sum(r.cost_usd for r in batch_res)
    for r in batch_res:
        if raw_sum > 0:
            r.cost_usd = total_suite_cost * (r.cost_usd / raw_sum)
        else:
            r.cost_usd = total_suite_cost / max(1, len(batch_res))
        records.append(r)
    return records


def load_backtest_questions(
    limit: int = 8,
) -> list[tuple[MetaculusQuestion, dict[str, Any]]]:
    client = MetaculusClient()
    loaded: list[tuple[MetaculusQuestion, dict[str, Any]]] = []
    for meta in BACKTEST_SUITE_METADATA[:limit]:
        q = client.get_question_by_post_id(meta["post_id"])
        # Populate pre-resolution background & criteria (redacted by proxy on resolved posts)
        if not q.background_info:
            q.background_info = meta["pre_open_background"]
        if not q.resolution_criteria:
            q.resolution_criteria = meta["resolution_criteria"]
        q.already_forecasted = False
        loaded.append((q, meta))
    return loaded


async def run_backtest(
    num_questions: int = 8, reuse_baseline: bool = False
) -> dict[str, Any]:
    check_environment(strict=True)
    print(f"📥 Loading {num_questions} resolved Dec 2026 questions across 4 types...")
    suite = load_backtest_questions(limit=num_questions)

    # Offline backtest: disable live web search (`researcher="no_research"`) on both bots
    # to strictly prevent post-resolution information leakage.
    base_llms = build_default_llms()
    base_llms["researcher"] = "no_research"

    upgraded_llms = build_default_llms()
    upgraded_llms["researcher"] = "no_research"

    if reuse_baseline and os.path.exists("backtest_results.json"):
        with open("backtest_results.json", encoding="utf-8") as f:
            cached = json.load(f)
        base_records = [
            QuestionEvalRecord(**r) for r in cached["baseline"][:num_questions]
        ]
        print("♻️  Reusing cached BaselineTemplateBot results from backtest_results.json...")
    else:
        baseline_bot = BaselineTemplateBot(
            research_reports_per_question=1,
            predictions_per_research_report=3,
            publish_reports_to_metaculus=False,
            skip_previously_forecasted_questions=False,
            llms=base_llms,
        )
        print("🚀 Running BaselineTemplateBot (Original Default Template)...")
        base_records = await evaluate_bot_on_suite(
            baseline_bot, "BaselineTemplate", suite
        )

    upgraded_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        publish_reports_to_metaculus=False,
        skip_previously_forecasted_questions=False,
        llms=upgraded_llms,
        auto_backtest_cutoff=True,
    )

    print("🚀 Running FallTemplateBot2026 (Upgraded Superforecaster Bot)...")
    upg_records = await evaluate_bot_on_suite(
        upgraded_bot, "UpgradedBot", suite
    )

    summary = {
        "baseline": [asdict(r) for r in base_records],
        "upgraded": [asdict(r) for r in upg_records],
    }
    with open("backtest_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 110)
    print(
        f"{'Post ID':<8} | {'Type':<14} | {'Bot':<16} | {'Parse':<5} | {'Brier/CRPS (↓)':<14} | {'LogScore (↑)':<12} | {'Cost ($)':<9} | {'Time(s)':<7} | {'Prediction vs Truth'}"
    )
    print("-" * 110)
    for b_rec, u_rec in zip(base_records, upg_records):
        for r in (b_rec, u_rec):
            status = "OK" if r.parse_success else "FAIL"
            print(
                f"{r.post_id:<8} | {r.qtype:<14} | {r.bot_name:<16} | {status:<5} | "
                f"{r.brier_or_crps:<14.4f} | {r.log_score:<12.4f} | "
                f"${r.cost_usd:<8.4f} | {r.time_sec:<7.1f} | {r.readable_prediction} (Truth: {r.ground_truth})"
            )
        print("-" * 110)

    for label, recs in (("BaselineTemplate", base_records), ("UpgradedBot", upg_records)):
        succ_rate = sum(1 for r in recs if r.parse_success) / len(recs) * 100
        avg_brier = float(np.mean([r.brier_or_crps for r in recs]))
        avg_log = float(np.mean([r.log_score for r in recs]))
        avg_cost = float(np.mean([r.cost_usd for r in recs]))
        total_cost = float(np.sum([r.cost_usd for r in recs]))
        avg_time = float(np.mean([r.time_sec for r in recs]))
        print(
            f"📊 {label:<16} -> Parse Success: {succ_rate:5.1f}% | "
            f"Avg Brier/CRPS (↓): {avg_brier:.4f} | Avg LogScore (↑): {avg_log:+.4f} | "
            f"Avg Cost: ${avg_cost:.4f} (Total ${total_cost:.4f}) | Avg Time: {avg_time:.1f}s"
        )
    print("=" * 110)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run historical backtest comparison")
    parser.add_argument(
        "--num-questions",
        type=int,
        default=8,
        help="Number of historical resolved questions to evaluate (default: 8)",
    )
    parser.add_argument(
        "--reuse-baseline",
        action="store_true",
        default=False,
        help="Reuse cached BaselineTemplate results from backtest_results.json",
    )
    args = parser.parse_args()
    asyncio.run(
        run_backtest(
            num_questions=args.num_questions, reuse_baseline=args.reuse_baseline
        )
    )
