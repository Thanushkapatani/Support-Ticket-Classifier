"""Streamlit dashboard backed by the FastAPI service."""

import altair as alt
import pandas as pd
import streamlit as st

from support_ticket_classifier.dashboard_client import (
    ApiClient, DashboardError, batch_records, result_record, safe_spreadsheet_value,
)

PAGES = (
    "Overview", "Ticket Analyzer", "AI Resolution Assistant",
    "Bulk Ticket Analysis", "Analytics Dashboard", "Model Performance",
)
PRIORITY_ORDER = ["critical", "high", "medium", "low"]
TONE_ORDER = ["negative", "neutral", "positive"]
BRAND = "#007c78"
_STYLES = """
<style>
[data-testid="stAppViewContainer"] {background:#f3f6fa;color:#172940;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stAppDeployButton"] {display:none;}
[data-testid="stMainBlockContainer"] {max-width:1260px;padding-top:2.7rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#182b42;}
[data-testid="stSidebar"] :is(p, h1, h2, h3, label, span) {color:#e7eff8;}
[data-testid="stSidebar"] hr {border-color:#425871;}
[data-testid="stSidebar"] [data-testid="stAlert"] :is(p, span) {color:#143840;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:1rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.32rem .5rem;border-radius:8px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#233f5d;}
[data-testid="stMetric"] {background:#fff;border:1px solid #dbe4ee;border-radius:13px;padding:.8rem 1rem;}
[data-testid="stMetricValue"] {font-size:clamp(1rem,2.4vw,1.6rem);color:#142b46;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] :is(div, p, span) {
  overflow-wrap:anywhere;white-space:normal;text-overflow:clip;overflow:visible;
}
[data-testid="stText"] {white-space:pre-wrap;overflow-wrap:anywhere;}
[data-testid="stForm"] {background:white;border-color:#dae4ef;border-radius:13px;}
.hero {background:linear-gradient(125deg,#162c46,#105953);border-radius:18px;color:white;padding:clamp(1.3rem,3vw,2.7rem);margin:0 0 1.35rem;}
.hero h1 {font-size:clamp(1.65rem,4vw,3.05rem);color:white;line-height:1.12;margin:0 0 .7rem;}
.hero p {font-size:1.05rem;color:#e0f3ef;max-width:49rem;margin:0;}
.flow {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin-bottom:1rem;}
.flow > div {background:#fff;border:1px solid #dbe4ee;border-top:3px solid #007c78;border-radius:12px;padding:.9rem 1rem;}
.flow strong {color:#183753;}
.flow p {margin:.28rem 0 0;color:#475a71;}
@media (max-width:720px) {.flow {grid-template-columns:1fr;}}
</style>
"""


def _heading(title: str, description: str):
    st.title(title)
    st.caption(description)


def _metrics(values, count: int):
    for column, (label, value) in zip(st.columns(count), values):
        column.metric(label, value)


def _bullets(items):
    for item in items:
        st.text(f"• {item}")


def _record(result: dict):
    st.session_state.setdefault("history", []).append(result_record(result))


def _ticket_form(key: str, label: str, *, resolution: bool = False, llm_enabled: bool = False):
    with st.form(key):
        text = st.text_area(
            "Ticket body", height=145, max_chars=8_000,
            placeholder="Describe the issue, the affected service, and when it started.",
            key=f"{key}_body",
        )
        with st.expander("Optional intake context"):
            scope, urgency = st.columns(2)
            impact = scope.selectbox(
                "Affected users", ["unknown", "single_user", "team", "widespread"],
                format_func=lambda value: value.replace("_", " ").title(),
            )
            deadline = urgency.number_input("Deadline in hours", min_value=0.0, value=None)
            blocked = scope.selectbox("Business workflow blocked", [None, True, False],
                                      format_func=lambda value: {None: "Unknown", True: "Yes", False: "No"}[value])
            confirmed = urgency.checkbox("Confirmed security incident")
        use_llm = False
        if resolution and llm_enabled:
            use_llm = st.checkbox("Use configured live LLM")
        submitted = st.form_submit_button(label, type="primary")
    context = {
        "impact": impact,
        "business_blocked": blocked,
        "deadline_hours": deadline,
        "confirmed_security_incident": True if confirmed else None,
    }
    return submitted, text, context, use_llm


def overview(client: ApiClient, health: dict):
    st.html("""
    <section class="hero">
      <h1>Intelligent Support Ticket Classifier</h1>
      <p>Analyze incoming tickets, recommend where they should go, and draft replies grounded in support knowledge for agent review.</p>
    </section>
    """)
    if health.get("metrics_available"):
        try:
            quality = client.metrics()["dataset_quality"]
        except DashboardError as error:
            st.warning(str(error))
        else:
            _metrics([
                ("Workbook tickets", f"{quality['source_records']:,}"),
                ("Distinct text templates", quality["distinct_templates"]),
                ("Validation groups", quality["validation_groups"]),
            ], 3)

    st.subheader("System architecture")
    st.html("""
    <div class="flow">
      <div><strong>Streamlit dashboard</strong><p>Collects ticket bodies or files and renders results and charts.</p></div>
      <div><strong>FastAPI service</strong><p>Validates requests, bounds uploads, and returns structured JSON.</p></div>
      <div><strong>ML and knowledge pipeline</strong><p>Classifies text, scores tone and urgency, and retrieves cited support guidance.</p></div>
    </div>
    """)
    st.subheader("Available workflows")
    first, second = st.columns(2)
    with first:
        st.markdown("**Ticket Analyzer**  \nCategory, urgency, sentiment, and routing in one result.")
        st.markdown("**Bulk Ticket Analysis**  \nProcess CSV or XLSX files and export results.")
    with second:
        st.markdown("**AI Resolution Assistant**  \nReview grounded drafts, supporting articles, and escalation reasons.")
        st.markdown("**Analytics and Model Performance**  \nInspect session results and the recorded workbook benchmark.")


def _show_analysis(result: dict):
    analysis, route = result["analysis"], result["routing"]
    priority, sentiment = analysis["priority"], analysis["sentiment"]
    st.subheader("Ticket assessment")
    _metrics([
        ("Category", analysis["category"]["label"]),
        ("Priority", priority["level"].title()),
        ("Sentiment", sentiment["label"].title()),
        ("Raw VADER score" if sentiment["method"].startswith("vader") else "Transformer tone score",
         f"{sentiment['scores']['compound']:+.3f}"),
    ], 4)
    left, right = st.columns(2)
    with left:
        st.markdown("**Recommended department**")
        st.text(route["suggested_department"] or "Unassigned")
    with right:
        st.markdown("**Recommended queue**")
        st.text(route["recommended_queue"])
    if analysis["human_review"]["recommended"] or route["escalation_recommended"]:
        st.warning("Human review recommended")
    with st.expander("Assessment and routing reasons", expanded=True):
        st.text(priority["explanation"])
        st.text(sentiment["explanation"])
        _bullets(route["reasons"])
        for name, reasons in analysis["human_review"]["reasons"].items():
            if reasons:
                st.markdown(f"**{name.title()} review**")
                _bullets(reasons)


def analyzer(client: ApiClient, _health: dict):
    _heading("Ticket Analyzer", "Classify a complaint and see the evidence behind urgency and routing.")
    submitted, text, context, _ = _ticket_form("analyze", "Analyze ticket")
    if submitted:
        st.session_state.pop("analysis_result", None)
        try:
            with st.spinner("Analyzing ticket…"):
                result = client.analyze(text, context)
        except DashboardError as error:
            st.error(str(error))
        else:
            st.session_state["analysis_result"] = result
            _record(result)
    if "analysis_result" in st.session_state:
        _show_analysis(st.session_state["analysis_result"])


_MODES = {
    "generated_draft": "Live LLM · grounded draft",
    "offline_draft": "Offline · knowledge-base draft",
    "provider_unavailable": "Offline fallback · provider unavailable",
    "invalid_model_output": "Offline fallback · model output rejected",
    "manual_review": "Manual review · draft withheld",
}


def assistant(client: ApiClient, health: dict):
    _heading("AI Resolution Assistant", "Review a cited customer draft before taking action.")
    submitted, text, context, use_llm = _ticket_form(
        "resolve", "Generate draft", resolution=True, llm_enabled=bool(health.get("llm_enabled")),
    )
    if submitted:
        st.session_state.pop("resolution_result", None)
        try:
            with st.spinner("Preparing resolution…"):
                result = client.resolve(text, context, use_llm)
        except DashboardError as error:
            st.error(str(error))
        else:
            st.session_state["resolution_result"] = result
            _record(result)
    result = st.session_state.get("resolution_result")
    if result is None:
        return
    draft = result["resolution"]
    st.subheader("Resolution draft")
    st.info(_MODES[draft["status"]])
    if draft["human_review_required"]:
        st.warning("Human approval required before using this draft.")
    if draft["error"]:
        st.caption(draft["error"])
    if draft["customer_response"]:
        with st.container(border=True):
            st.markdown("**Suggested customer response**")
            st.text(draft["customer_response"])
    left, right = st.columns(2)
    with left:
        st.markdown("**Troubleshooting steps**")
        if draft["troubleshooting_steps"]:
            for index, step in enumerate(draft["troubleshooting_steps"], start=1):
                st.text(f"{index}. {step}")
        else:
            st.caption("An agent should assess this ticket first.")
        st.markdown("**Internal agent notes**")
        _bullets(draft["internal_agent_notes"])
    with right:
        escalation = draft["escalation_recommendation"]
        st.markdown("**Escalation recommendation**")
        st.text(f"{'Review in' if escalation['recommended'] else 'Route to'} {escalation['queue']}")
        _bullets(escalation["reasons"])
        st.markdown("**Knowledge base citations**")
        citations = draft["supporting_knowledge_references"]
        if citations:
            for article in citations:
                st.text(f"{article['article_id']} · {article['title']} ({article['status']})")
        else:
            st.caption("The draft has no supporting articles.")
        with st.expander("Retrieved candidates"):
            for article in draft["retrieved_knowledge_references"]:
                st.text(f"{article['article_id']} · {article['title']}")
            if not draft["retrieved_knowledge_references"]:
                st.caption("No qualifying articles.")
    with st.expander("Ticket assessment"):
        _show_analysis(result)


def bulk(client: ApiClient, _health: dict):
    _heading("Bulk Ticket Analysis", "Process up to 500 tickets and download the results.")
    st.caption("Upload a UTF-8 CSV or XLSX up to 2 MiB with a text or Ticket Body column. Ticket IDs are optional.")
    with st.form("batch"):
        upload = st.file_uploader("Ticket file", type=["csv", "xlsx"])
        submitted = st.form_submit_button("Analyze file", type="primary")
    if submitted:
        st.session_state.pop("batch_result", None)
        if upload is None:
            st.error("Choose a ticket file before submitting.")
        else:
            try:
                with st.spinner("Analyzing batch…"):
                    result = client.batch(upload.name, upload.getvalue())
            except DashboardError as error:
                st.error(str(error))
            else:
                st.session_state["batch_result"] = result
                for row in result["rows"]:
                    if row["result"]:
                        _record(row["result"])
    result = st.session_state.get("batch_result")
    if result is None:
        return
    _metrics([("Ticket rows", result["total"]), ("Analyzed", result["succeeded"]), ("Needs correction", result["failed"])], 3)
    table = pd.DataFrame(batch_records(result))
    st.dataframe(table, width="stretch", hide_index=True)
    csv_data = table.apply(lambda column: column.map(safe_spreadsheet_value)).to_csv(index=False)
    st.download_button("Download results CSV", csv_data, "ticket-results.csv", "text/csv")


def _distribution(data: pd.DataFrame, field: str, order: list[str] | None = None):
    counts = data[field].value_counts().rename_axis(field).reset_index(name="Tickets")
    label = field.title()
    chart = alt.Chart(counts).mark_bar(color=BRAND, cornerRadiusEnd=4).encode(
        x=alt.X("Tickets:Q", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y(f"{field}:N", title=None, sort=order or "-x"),
        tooltip=[alt.Tooltip(f"{field}:N", title=label), "Tickets:Q"],
    ).properties(height=185)
    st.altair_chart(chart, width="stretch")


def analytics(_client: ApiClient, _health: dict):
    _heading("Analytics Dashboard", "Explore analyses from this browser session. Repeat submissions count as separate analyses.")
    history = st.session_state.get("history", [])
    if not history:
        st.info("Analyze a ticket or upload a batch to populate the charts.")
        return
    data = pd.DataFrame(history)
    _metrics([
        ("Analyzed tickets", len(data)), ("Review recommended", int(data["human_review"].sum())),
        ("High or critical", int(data["priority"].isin({"high", "critical"}).sum())),
    ], 3)
    st.subheader("Category distribution")
    _distribution(data, "category")
    left, right = st.columns(2)
    with left:
        st.subheader("Priority distribution")
        _distribution(data, "priority", PRIORITY_ORDER)
    with right:
        st.subheader("Sentiment distribution")
        _distribution(data, "sentiment", TONE_ORDER)


_METRICS = (("accuracy", "Accuracy"), ("macro_precision", "Macro precision"),
            ("macro_recall", "Macro recall"), ("macro_f1", "Macro F1"))


def performance(client: ApiClient, _health: dict):
    _heading("Model Performance", "Recorded workbook benchmark on held-out template groups.")
    try:
        report = client.metrics()
    except DashboardError as error:
        st.error(str(error))
        return
    st.caption(
        f"{report['protocol']} · {report['outer_fold_count']} outer folds · "
        f"{report['evaluated_templates']} templates in {report['evaluated_groups']} groups"
    )
    st.warning(report["independent_test"]["reason"])
    models = report["models"]
    default = report["selected_model"]
    selected = st.selectbox("Benchmark model", list(models), index=list(models).index(default))
    scores = models[selected]
    _metrics([(label, f"{scores[key]:.1%}") for key, label in _METRICS], 4)

    st.subheader("Model comparison")
    metric_key = st.selectbox("Comparison metric", [key for key, _ in _METRICS],
                              format_func=lambda key: dict(_METRICS)[key])
    comparison = pd.DataFrame([{"Model": name, "Score": item[metric_key]} for name, item in models.items()])
    chart = alt.Chart(comparison).mark_bar(color=BRAND, cornerRadiusEnd=4).encode(
        x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        tooltip=["Model:N", alt.Tooltip("Score:Q", format=".1%")],
    ).properties(height=225)
    st.altair_chart(chart, width="stretch")

    st.subheader("Confusion matrix")
    categories = report["categories"]
    cells = pd.DataFrame([
        {"Actual": actual, "Predicted": predicted, "Tickets": scores["confusion_matrix"][i][j]}
        for i, actual in enumerate(categories) for j, predicted in enumerate(categories)
    ])
    matrix = alt.Chart(cells).encode(
        x=alt.X("Predicted:N", sort=categories, axis=alt.Axis(labelAngle=-35, labelLimit=115)),
        y=alt.Y("Actual:N", sort=categories),
    )
    colors = matrix.mark_rect().encode(
        color=alt.Color("Tickets:Q", scale=alt.Scale(scheme="tealblues")),
        tooltip=["Actual:N", "Predicted:N", "Tickets:Q"],
    )
    labels = matrix.mark_text().encode(text="Tickets:Q", color=alt.value("#0b233b"))
    st.altair_chart((colors + labels).properties(height=310), width="stretch")
    with st.expander("Per-category metrics"):
        st.dataframe(pd.DataFrame(scores["per_category"]).T, width="stretch")

    quality = report["dataset_quality"]
    st.subheader("Dataset quality")
    _metrics([
        ("Workbook rows", quality["source_records"]),
        ("Repeated exact bodies", quality["exact_body_repeat_rows"]),
        ("Rows flagged for label review", quality["rows_marked_for_label_review"]),
    ], 3)
    conflicts = quality["label_conflicts"]
    if "priority" in conflicts and "sentiment" in conflicts:
        priority_rows = conflicts["priority"]["exact_body_rows"]
        sentiment_rows = conflicts["sentiment"]["exact_body_rows"]
        st.caption(
            f"Identical ticket bodies have conflicting priority labels on {priority_rows} rows "
            f"and conflicting sentiment labels on {sentiment_rows} rows."
        )
    st.caption(
        f"Source workbook: {report['source_workbook']}. "
        "These are category benchmark scores. Priority, sentiment, and resolution performance require independent evaluation."
    )


def main():
    st.set_page_config(page_title="Support Ticket Classifier", layout="wide", initial_sidebar_state="auto")
    st.html(_STYLES)
    client = ApiClient()
    with st.sidebar:
        st.markdown("### Support Ticket Classifier")
        st.caption("Triage and resolution dashboard")
        st.divider()
        page = st.radio("Pages", PAGES, label_visibility="collapsed")
        st.divider()
        try:
            health = client.health()
        except DashboardError:
            health = {}
        if health.get("model_loaded"):
            st.success("Backend ready")
        else:
            st.warning("Backend unavailable")
        mode = "Optional live provider enabled" if health.get("llm_enabled") else "Offline resolution mode"
        st.caption(mode)
    views = dict(zip(PAGES, (overview, analyzer, assistant, bulk, analytics, performance)))
    views[page](client, health)


if __name__ == "__main__":
    main()
