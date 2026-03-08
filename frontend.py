import os

import requests
import streamlit as st

API = os.environ.get("FRONTEND_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Newsgroups Search",
                   page_icon="🔍", layout="centered")

st.title("Newsgroups Semantic Search")

# ── Init session state ─────────────────────────────────────────────────────────
if "cache_stats" not in st.session_state:
    st.session_state["cache_stats"] = None

if "threshold" not in st.session_state:
    # Fetch the live threshold from the server once on startup
    try:
        resp = requests.get(f"{API}/health", timeout=5)
        resp.raise_for_status()
        st.session_state["threshold"] = float(
            resp.json().get("similarity_threshold", 0.82)
        )
    except Exception:
        st.session_state["threshold"] = 0.82

# ── Search ─────────────────────────────────────────────────────────────────────
query = st.text_input("Enter query")
if st.button("Search", type="primary", disabled=not query.strip()):
    with st.spinner("Searching..."):
        try:
            res = requests.post(
                f"{API}/query", json={"query": query}, timeout=30)
            res.raise_for_status()
            data = res.json()
        except requests.exceptions.ConnectionError:
            st.error(
                f"Cannot reach the API at {API}. Make sure the server is running.")
            st.stop()
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    # Defensive access — guard against incomplete API responses
    cache_hit = data.get("cache_hit", False)
    similarity_score = data.get("similarity_score")
    matched_query = data.get("matched_query")
    dominant_cluster = data.get("dominant_cluster")
    result_payload = data.get("result", {})
    if not isinstance(result_payload, dict):
        result_payload = {}
    results = result_payload.get("top_results", [])

    if not isinstance(results, list):
        st.error("Unexpected response format from API.")
        st.stop()

    # ── Cache status ───────────────────────────────────────────────────────────
    if cache_hit:
        st.success(
            f"Cache hit, Score: **{similarity_score}**  \n"
            f"Matched previous query: *\"{matched_query}\"*"
        )
    else:
        st.info("Cache MISS.")

    if dominant_cluster is not None:
        st.caption(f"Dominant topic cluster: **{dominant_cluster}**")
    st.divider()

    # ── Results ────────────────────────────────────────────────────────────────
    st.subheader(f"Top {len(results)} results")
    for i, r in enumerate(results, 1):
        row = r if isinstance(r, dict) else {}
        category = row.get("category", "unknown")
        similarity = row.get("cosine_similarity")
        similarity_text = f"{float(similarity):.4f}" if isinstance(
            similarity, (int, float)) else "N/A"
        with st.expander(f"**#{i}** · `{category}` · similarity {similarity_text}"):
            st.write(row.get("text", ""))

st.divider()

# ── Cache stats ────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Cache Stats")
    if st.button("Refresh stats"):
        try:
            resp = requests.get(f"{API}/cache/stats", timeout=5)
            resp.raise_for_status()
            st.session_state["cache_stats"] = resp.json()
        except Exception as e:
            st.error(f"Could not reach the API: {e}")

    # Render from session_state so metrics survive re-renders
    stats = st.session_state.get("cache_stats")
    if stats is None:
        st.caption("Click refresh to load cache stats.")
        total_entries = 0
        hit_rate = 0.0
        hit_count = 0
        miss_count = 0
    elif isinstance(stats, dict):
        total_entries = stats.get("total_entries", 0)
        hit_rate = stats.get("hit_rate", 0.0)
        hit_count = stats.get("hit_count", 0)
        miss_count = stats.get("miss_count", 0)
    else:
        st.warning("Cache stats response was malformed; showing default values.")
        total_entries = 0
        hit_rate = 0.0
        hit_count = 0
        miss_count = 0

    try:
        hit_rate_value = float(hit_rate)
    except (TypeError, ValueError):
        hit_rate_value = 0.0

    st.metric("Total cached queries", total_entries)
    st.metric("Hit rate", f"{hit_rate_value:.0%}")
    col_a, col_b = st.columns(2)
    col_a.metric("Hits", hit_count)
    col_b.metric("Misses", miss_count)

with col2:
    st.subheader("Clear Cache")
    if st.button("Flush cache", type="secondary"):
        try:
            resp = requests.delete(f"{API}/cache", timeout=5)
            resp.raise_for_status()
            st.session_state["cache_stats"] = None
            st.success("Cache cleared.")
        except Exception as e:
            st.error(f"Could not reach the API: {e}")

st.divider()

# ── Threshold explorer ─────────────────────────────────────────────────────────
st.subheader("Similarity Threshold")
st.caption(
    "Controls how similar two queries must be before the cache treats them equally."
)

new_threshold = st.slider(
    "Threshold",
    min_value=0.70,
    max_value=0.95,
    value=st.session_state["threshold"],
    step=0.01,
)
st.session_state["threshold"] = new_threshold

col3, col4 = st.columns(2)

with col3:
    if st.button("Apply threshold"):
        try:
            resp = requests.post(
                f"{API}/cache/threshold",
                json={"threshold": new_threshold},
                timeout=5,
            )
            resp.raise_for_status()
            res = resp.json()
            st.session_state["threshold"] = float(res["new_threshold"])
            st.success(
                f"Updated: {res['old_threshold']} → {res['new_threshold']}")
        except Exception as e:
            st.error(f"Could not reach API: {e}")

with col4:
    explain_query = st.text_input(
        "Test a query against all thresholds", key="explain")
    if st.button("Explain") and explain_query.strip():
        try:
            resp = requests.post(
                f"{API}/cache/threshold/explain",
                json={"query": explain_query},
                timeout=10,
            )
            resp.raise_for_status()
            sweep = resp.json()["threshold_sweep"]
            st.write("What each threshold would return from the current cache:")
            for t, matched in sweep.items():
                label = f'*"{matched}"*' if matched else "no match"
                st.markdown(f"{t}** → {label}")
        except Exception as e:
            st.error(f"Could not reach the API: {e}")
