from datetime import datetime, timedelta
import json
from typing_extensions import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from graph.state import AgentState, show_agent_reasoning
from tools.api import (
    get_company_news,
    get_financial_metrics,
    get_insider_trades,
    get_market_cap,
    search_line_items,
)
from utils.llm import call_llm
from utils.progress import progress


__all__ = ["michael_burry_agent"]


class MichaelBurrySignal(BaseModel):
    signal: Literal["bullish", "bearish", "neutral"]
    confidence: float  # 0–100
    reasoning: str


def michael_burry_agent(state: AgentState):
    """Analyzes stocks using Michael Burry's deep-value, contrarian principles:
    1. Free cash flow yield first - pay a low multiple of the cash the business throws off.
    2. Hard asset backing - net current asset value and book value as a floor.
    3. A balance sheet that can survive - Burry hunts cheap, not distressed.
    4. Insider buying as management's own vote of confidence.
    5. Contrarian sentiment - negative headlines are an opportunity, not a veto.
    """
    data = state["data"]
    end_date = data["end_date"]
    tickers = data["tickers"]

    # Burry reads the last year of filings and headlines
    start_date = (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")

    analysis_data = {}
    burry_analysis = {}

    for ticker in tickers:
        progress.update_status("michael_burry_agent", ticker, "Fetching financial metrics")
        metrics = get_financial_metrics(ticker, end_date, period="annual", limit=5)

        progress.update_status("michael_burry_agent", ticker, "Gathering financial line items")
        financial_line_items = search_line_items(
            ticker,
            [
                "free_cash_flow",
                "net_income",
                "operating_income",
                "total_debt",
                "cash_and_equivalents",
                "total_assets",
                "total_liabilities",
                "current_assets",
                "current_liabilities",
                "shareholders_equity",
                "outstanding_shares",
            ],
            end_date,
            period="annual",
            limit=5,
        )

        progress.update_status("michael_burry_agent", ticker, "Getting market cap")
        market_cap = get_market_cap(ticker, end_date)

        progress.update_status("michael_burry_agent", ticker, "Fetching insider trades")
        insider_trades = get_insider_trades(ticker, end_date, start_date=start_date, limit=100)

        progress.update_status("michael_burry_agent", ticker, "Fetching company news")
        company_news = get_company_news(ticker, end_date, start_date=start_date, limit=100)

        progress.update_status("michael_burry_agent", ticker, "Analyzing free cash flow value")
        value_analysis = analyze_value(metrics, financial_line_items, market_cap)

        progress.update_status("michael_burry_agent", ticker, "Analyzing asset backing")
        asset_analysis = analyze_asset_backing(financial_line_items, market_cap)

        progress.update_status("michael_burry_agent", ticker, "Analyzing balance sheet risk")
        balance_sheet_analysis = analyze_balance_sheet(metrics, financial_line_items)

        progress.update_status("michael_burry_agent", ticker, "Analyzing insider activity")
        insider_analysis = analyze_insider_activity(insider_trades)

        progress.update_status("michael_burry_agent", ticker, "Analyzing contrarian sentiment")
        contrarian_analysis = analyze_contrarian_sentiment(company_news)

        # Burry's weighting: valuation dominates, the balance sheet is the veto,
        # insiders and sentiment are confirming evidence only.
        total_score = (
            value_analysis["score"]
            + asset_analysis["score"]
            + balance_sheet_analysis["score"]
            + insider_analysis["score"]
            + contrarian_analysis["score"]
        )
        max_possible_score = 15  # 5 + 4 + 3 + 2 + 1

        if total_score >= 0.7 * max_possible_score:
            signal = "bullish"
        elif total_score <= 0.3 * max_possible_score:
            signal = "bearish"
        else:
            signal = "neutral"

        analysis_data[ticker] = {
            "signal": signal,
            "score": total_score,
            "max_score": max_possible_score,
            "value_analysis": value_analysis,
            "asset_analysis": asset_analysis,
            "balance_sheet_analysis": balance_sheet_analysis,
            "insider_analysis": insider_analysis,
            "contrarian_analysis": contrarian_analysis,
        }

        progress.update_status("michael_burry_agent", ticker, "Generating Michael Burry analysis")
        burry_output = generate_burry_output(
            ticker=ticker,
            analysis_data=analysis_data[ticker],
            model_name=state["metadata"]["model_name"],
            model_provider=state["metadata"]["model_provider"],
        )

        burry_analysis[ticker] = {
            "signal": burry_output.signal,
            "confidence": burry_output.confidence,
            "reasoning": burry_output.reasoning,
        }

        progress.update_status("michael_burry_agent", ticker, "Done")

    message = HumanMessage(content=json.dumps(burry_analysis), name="michael_burry_agent")

    if state["metadata"].get("show_reasoning"):
        show_agent_reasoning(burry_analysis, "Michael Burry Agent")

    state["data"]["analyst_signals"]["michael_burry_agent"] = burry_analysis

    return {"messages": [message], "data": state["data"]}


def _latest_attr(financial_line_items: list, name: str) -> float | None:
    """Return the most recent non-null value of a line item, if any."""
    for item in reversed(financial_line_items or []):
        value = getattr(item, name, None)
        if value is not None:
            return value
    return None


def analyze_value(metrics: list, financial_line_items: list, market_cap: float | None) -> dict:
    """Burry's first screen: how much free cash flow do I get per dollar of enterprise value?
    He wants a double-digit FCF yield and a low multiple of operating earnings.
    Max score: 5.
    """
    score = 0
    details = []

    if not financial_line_items or not market_cap or market_cap <= 0:
        return {"score": score, "details": "Insufficient data for valuation analysis"}

    free_cash_flow = _latest_attr(financial_line_items, "free_cash_flow")
    total_debt = _latest_attr(financial_line_items, "total_debt") or 0
    cash = _latest_attr(financial_line_items, "cash_and_equivalents") or 0
    operating_income = _latest_attr(financial_line_items, "operating_income")

    enterprise_value = market_cap + total_debt - cash

    # 1. Free cash flow yield on enterprise value
    if free_cash_flow is not None and enterprise_value > 0:
        fcf_yield = free_cash_flow / enterprise_value
        details.append(f"FCF/EV yield = {fcf_yield:.1%} (FCF {free_cash_flow:,.0f} / EV {enterprise_value:,.0f})")
        if fcf_yield >= 0.15:
            score += 3
            details.append("FCF yield >=15%: the kind of cash-on-cash return Burry looks for.")
        elif fcf_yield >= 0.10:
            score += 2
            details.append("FCF yield >=10%: cheap on cash flow.")
        elif fcf_yield >= 0.05:
            score += 1
            details.append("FCF yield >=5%: fairly priced, not a bargain.")
        else:
            details.append("FCF yield below 5% or negative: no margin of safety on cash flow.")
    else:
        details.append("Cannot compute FCF/EV yield (missing free cash flow or non-positive EV).")

    # 2. EV / EBIT, using operating income as the EBIT proxy
    if operating_income and operating_income > 0 and enterprise_value > 0:
        ev_to_ebit = enterprise_value / operating_income
        details.append(f"EV/EBIT = {ev_to_ebit:.1f}x")
        if ev_to_ebit < 8:
            score += 2
            details.append("EV/EBIT under 8x: deep value territory.")
        elif ev_to_ebit < 12:
            score += 1
            details.append("EV/EBIT under 12x: reasonably cheap.")
        else:
            details.append("EV/EBIT above 12x: too rich for a deep-value entry.")
    else:
        details.append("Cannot compute EV/EBIT (missing or negative operating income).")

    return {"score": score, "details": "; ".join(details)}


def analyze_asset_backing(financial_line_items: list, market_cap: float | None) -> dict:
    """Burry's Graham inheritance: what is the liquidation floor under the price?
    Net current asset value and tangible book value set that floor.
    Max score: 4.
    """
    score = 0
    details = []

    if not financial_line_items or not market_cap or market_cap <= 0:
        return {"score": score, "details": "Insufficient data for asset backing analysis"}

    current_assets = _latest_attr(financial_line_items, "current_assets")
    total_liabilities = _latest_attr(financial_line_items, "total_liabilities")
    shareholders_equity = _latest_attr(financial_line_items, "shareholders_equity")

    # 1. Net current asset value vs. market cap
    if current_assets is not None and total_liabilities is not None:
        net_current_asset_value = current_assets - total_liabilities
        details.append(f"NCAV = {net_current_asset_value:,.0f} vs market cap {market_cap:,.0f}")
        if net_current_asset_value > market_cap:
            score += 2
            details.append("Trading below net current asset value: a classic net-net.")
        elif net_current_asset_value > 0.5 * market_cap:
            score += 1
            details.append("NCAV covers over half the market cap: meaningful asset floor.")
        else:
            details.append("Little liquidation value behind the price.")
    else:
        details.append("Cannot compute NCAV (missing current assets or total liabilities).")

    # 2. Price to book
    if shareholders_equity and shareholders_equity > 0:
        price_to_book = market_cap / shareholders_equity
        details.append(f"P/B = {price_to_book:.2f}")
        if price_to_book < 1.0:
            score += 2
            details.append("Below book value: paying less than the accounting equity.")
        elif price_to_book < 1.5:
            score += 1
            details.append("Modest premium to book value.")
        else:
            details.append("Well above book value: no asset-based margin of safety.")
    else:
        details.append("Cannot compute P/B (missing or negative shareholders' equity).")

    return {"score": score, "details": "; ".join(details)}


def analyze_balance_sheet(metrics: list, financial_line_items: list) -> dict:
    """Cheap is not enough - the company has to survive long enough for the thesis to work.
    Burry avoids leverage he cannot underwrite.
    Max score: 3.
    """
    score = 0
    details = []

    if not financial_line_items:
        return {"score": score, "details": "No data for balance sheet analysis"}

    total_debt = _latest_attr(financial_line_items, "total_debt")
    cash = _latest_attr(financial_line_items, "cash_and_equivalents")
    shareholders_equity = _latest_attr(financial_line_items, "shareholders_equity")
    current_assets = _latest_attr(financial_line_items, "current_assets")
    current_liabilities = _latest_attr(financial_line_items, "current_liabilities")

    # 1. Leverage
    if total_debt is not None and shareholders_equity and shareholders_equity > 0:
        debt_to_equity = total_debt / shareholders_equity
        details.append(f"Debt/Equity = {debt_to_equity:.2f}")
        if debt_to_equity < 0.5:
            score += 2
            details.append("Low leverage: the balance sheet can wait out a bad tape.")
        elif debt_to_equity < 1.0:
            score += 1
            details.append("Moderate leverage.")
        else:
            details.append("High leverage: cheapness may be a value trap.")
    else:
        details.append("Cannot compute Debt/Equity (missing debt or non-positive equity).")

    # 2. Liquidity, and net cash as the strongest form of it
    if cash is not None and total_debt is not None and cash > total_debt:
        score += 1
        details.append(f"Net cash position ({cash:,.0f} cash vs {total_debt:,.0f} debt).")
    elif current_assets is not None and current_liabilities and current_liabilities > 0:
        current_ratio = current_assets / current_liabilities
        details.append(f"Current ratio = {current_ratio:.2f}")
        if current_ratio >= 1.5:
            score += 1
            details.append("Comfortable short-term liquidity.")
        else:
            details.append("Thin short-term liquidity.")
    else:
        details.append("Insufficient data to assess liquidity.")

    return {"score": score, "details": "; ".join(details)}


def analyze_insider_activity(insider_trades: list) -> dict:
    """Burry watches who is buying with their own money. Open-market insider buying in a
    beaten-down name is corroboration; routine selling tells you little.
    Max score: 2.
    """
    score = 0
    details = []

    if not insider_trades:
        return {"score": score, "details": "No insider trades in the period"}

    buy_value = 0.0
    sell_value = 0.0
    buys = 0
    sells = 0
    for trade in insider_trades:
        shares = trade.transaction_shares
        if shares is None:
            continue
        value = trade.transaction_value
        if value is None:
            price = trade.transaction_price_per_share
            value = shares * price if price is not None else 0.0
        if shares > 0:
            buys += 1
            buy_value += abs(value)
        elif shares < 0:
            sells += 1
            sell_value += abs(value)

    details.append(f"{buys} insider buys (~{buy_value:,.0f}) vs {sells} sells (~{sell_value:,.0f})")

    if buys == 0 and sells == 0:
        return {"score": score, "details": "; ".join(details) + "; no open-market transactions"}

    if buy_value > sell_value * 2:
        score += 2
        details.append("Insiders are net buyers by a wide margin.")
    elif buy_value > sell_value:
        score += 1
        details.append("Insiders are modest net buyers.")
    else:
        details.append("Insiders are net sellers.")

    return {"score": score, "details": "; ".join(details)}


def analyze_contrarian_sentiment(company_news: list) -> dict:
    """Burry buys what the tape hates. Heavy negative coverage on a cheap, solvent business is
    the setup, not the disqualifier - so pessimism scores rather than penalizes.
    Max score: 1.
    """
    score = 0
    details = []

    if not company_news:
        return {"score": score, "details": "No news coverage in the period"}

    negative = sum(1 for news in company_news if news.sentiment == "negative")
    total = len(company_news)
    details.append(f"{negative} negative headlines out of {total}")

    if negative >= 0.3 * total:
        score += 1
        details.append("Heavily negative coverage: the crowd has already left, which is when Burry looks.")
    else:
        details.append("Coverage is not pessimistic enough to be a contrarian setup.")

    return {"score": score, "details": "; ".join(details)}


def generate_burry_output(
    ticker: str,
    analysis_data: dict[str, any],
    model_name: str,
    model_provider: str,
) -> MichaelBurrySignal:
    """Generates an investment decision in the style of Michael Burry."""

    template = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a Michael Burry AI agent, making investment decisions using his principles:
            1. Buy free cash flow cheaply - the FCF yield on enterprise value is the first and most important test.
            2. Demand an asset floor - net current asset value and tangible book value limit how much you can lose.
            3. Refuse leverage you cannot underwrite - a cheap company with a fragile balance sheet is a value trap.
            4. Treat insider buying as corroboration; insiders spending their own money have read the same filings you have.
            5. Be contrarian - heavy negative coverage on a cheap, solvent business is the setup, not a reason to pass.
            6. Do your own work from the filings; the consensus narrative is not evidence.

            When providing your reasoning, be thorough and specific by:
            1. Leading with the valuation math that drove the decision (FCF/EV yield, EV/EBIT, P/B, NCAV)
            2. Stating what the downside protection is and where it comes from
            3. Naming the balance sheet risk explicitly, including leverage figures
            4. Citing insider activity and sentiment as secondary confirmation only
            5. Providing quantitative evidence with precise numbers
            6. Using Michael Burry's terse, blunt, data-first voice

            For example, if bullish: "17% FCF yield on EV, 5.2x EV/EBIT, and net cash. The market is pricing a permanent decline that the cash flows do not support. Insiders bought $4M in the open market..."
            For example, if bearish: "8% FCF yield sounds fine until you see 2.3x debt/equity and a current ratio of 0.9. You are being paid a small premium to underwrite a refinancing risk you cannot size..."

            Return a rational recommendation: bullish, bearish, or neutral, with a confidence level (0-100) and thorough reasoning.
            """
        ),
        (
            "human",
            """Based on the following analysis, create a Burry-style investment signal:

            Analysis Data for {ticker}:
            {analysis_data}

            Return JSON exactly in this format:
            {{
              "signal": "bullish" or "bearish" or "neutral",
              "confidence": float (0-100),
              "reasoning": "string"
            }}
            """
        )
    ])

    prompt = template.invoke({
        "analysis_data": json.dumps(analysis_data, indent=2),
        "ticker": ticker
    })

    def create_default_michael_burry_signal():
        return MichaelBurrySignal(signal="neutral", confidence=0.0, reasoning="Error in generating analysis; defaulting to neutral.")

    return call_llm(
        prompt=prompt,
        model_name=model_name,
        model_provider=model_provider,
        pydantic_model=MichaelBurrySignal,
        agent_name="michael_burry_agent",
        default_factory=create_default_michael_burry_signal,
    )
