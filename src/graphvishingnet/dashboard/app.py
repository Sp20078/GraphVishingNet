"""
GraphVishingNet Dashboard

Interactive Streamlit dashboard for exploring phishing detection results:
- Risk score overview and distribution
- Entity/relationship graph visualization (PyVis)
- Explanation evidence for flagged predictions
- Model comparison summary

Usage:
    streamlit run src/graphvishingnet/dashboard/app.py
"""

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
from pyvis.network import Network

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="GraphVishingNet — Phishing Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Data Loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data
def load_graph_data(data_dir: str = "data/raw") -> dict:
    """Load all CSV data."""
    data = {}
    for name in ["subscribers", "phones", "devices", "ips", "urls", "calls"]:
        data[name] = pd.read_csv(f"{data_dir}/{name}.csv")
    return data


@st.cache_data
def load_explanations(model_dir: str = "outputs/models") -> list:
    """Load explanations JSON."""
    path = Path(model_dir) / "explanations.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []


@st.cache_data
def load_results(model_dir: str = "outputs/models") -> dict:
    """Load model results."""
    results = {}
    model_dir = Path(model_dir)
    for f in model_dir.glob("*_results.json"):
        with open(f) as fh:
            results[f.stem.replace("_results", "")] = json.load(fh)
    return results


@st.cache_data
def build_network(data_dir: str = "data/raw") -> nx.MultiDiGraph:
    """Build a small subgraph for visualization."""
    from src.graphvishingnet.graph.build_graph import build_graph
    return build_graph(data_dir)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("🛡️ GraphVishingNet")
st.sidebar.markdown("**Phishing & Vishing Detection**\nin Telecom Networks")

page = st.sidebar.radio(
    "Navigation",
    ["📊 Overview", "🔍 Entity Explorer", "🕸️ Graph View", "📝 Explanations", "📈 Model Comparison"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Data Stats")
data = load_graph_data()
st.sidebar.metric("Subscribers", f"{len(data['subscribers']):,}")
st.sidebar.metric("Phone Numbers", f"{len(data['phones']):,}")
st.sidebar.metric("Total Calls", f"{len(data['calls']):,}")
st.sidebar.metric("Phishing Calls", f"{data['calls']['is_phishing'].sum():,}")

# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------

if page == "📊 Overview":
    st.title("🛡️ GraphVishingNet — Overview")
    st.markdown("Real-time phishing and vishing detection in telecom networks using Graph Neural Networks.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Subscribers", f"{len(data['subscribers']):,}")
    with col2:
        st.metric("Phone Numbers", f"{len(data['phones']):,}")
    with col3:
        n_calls = len(data['calls'])
        st.metric("Total Calls", f"{n_calls:,}")
    with col4:
        n_phish = data['calls']['is_phishing'].sum()
        st.metric("Phishing Calls", f"{n_phish:,}", f"{n_phish/n_calls:.1%}")

    st.markdown("---")

    # Phishing distribution
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Call Distribution")
        call_counts = data['calls']['is_phishing'].value_counts()
        call_labels = ['Legitimate', 'Phishing']
        call_values = [call_counts.get(False, 0), call_counts.get(True, 0)]
        st.bar_chart(pd.DataFrame({'Type': call_labels, 'Count': call_values}).set_index('Type'))

    with col_b:
        st.subheader("Calls by Hour")
        hourly = data['calls'].groupby(['hour', 'is_phishing']).size().unstack(fill_value=0)
        hourly.columns = ['Legitimate', 'Phishing']
        st.line_chart(hourly)

    st.markdown("---")
    st.subheader("Campaign Activity")
    campaigns = data['calls'][data['calls']['campaign_id'].notna()]
    if len(campaigns) > 0:
        camp_stats = campaigns.groupby('campaign_id').agg(
            calls=('call_id', 'count'),
            unique_phones=('source_phone', 'nunique'),
            avg_duration=('duration_sec', 'mean'),
        ).reset_index()
        st.dataframe(camp_stats, use_container_width=True)

# ---------------------------------------------------------------------------
# Page: Entity Explorer
# ---------------------------------------------------------------------------

elif page == "🔍 Entity Explorer":
    st.title("🔍 Entity Explorer")

    entity_type = st.selectbox("Select Entity Type", ["Phones", "Subscribers", "Devices", "IPs", "URLs"])

    if entity_type == "Phones":
        df = data['phones']
        st.dataframe(df, use_container_width=True, height=400)
        st.markdown(f"**{len(df)} phones** | {df['is_phishing'].sum()} phishing")

    elif entity_type == "Subscribers":
        df = data['subscribers']
        st.dataframe(df, use_container_width=True, height=400)

    elif entity_type == "Devices":
        df = data['devices']
        st.dataframe(df, use_container_width=True, height=400)
        st.markdown(f"**{len(df)} devices** | {df['is_phishing'].sum()} phishing")

    elif entity_type == "IPs":
        df = data['ips']
        st.dataframe(df, use_container_width=True, height=400)

    elif entity_type == "URLs":
        df = data['urls']
        st.dataframe(df, use_container_width=True, height=400)

    # Call search
    st.markdown("---")
    st.subheader("Call Search")
    search_phone = st.text_input("Search by Phone ID (e.g., PHN-001161)")
    if search_phone:
        calls = data['calls'][
            (data['calls']['source_phone'] == search_phone) |
            (data['calls']['target_phone'] == search_phone)
        ]
        if len(calls) > 0:
            st.dataframe(calls.head(100), use_container_width=True)
            st.markdown(f"Found **{len(calls)}** calls")
        else:
            st.warning("No calls found for this phone.")

# ---------------------------------------------------------------------------
# Page: Graph View
# ---------------------------------------------------------------------------

elif page == "🕸️ Graph View":
    st.title("🕸️ Knowledge Graph Viewer")

    st.markdown("Explore the telecom knowledge graph. Select a campaign or phone to visualize its neighborhood.")

    viz_mode = st.radio("Visualization Mode", ["Campaign Neighborhood", "Shared Resources", "Call Network"], horizontal=True)

    if viz_mode == "Campaign Neighborhood":
        campaigns = data['calls'][data['calls']['campaign_id'].notna()]['campaign_id'].unique()
        selected_camp = st.selectbox("Select Campaign", campaigns)

        if selected_camp:
            camp_calls = data['calls'][data['calls']['campaign_id'] == selected_camp]
            phones_in_camp = set(camp_calls['source_phone'].tolist() + camp_calls['target_phone'].tolist())

            # Build subgraph
            G = build_network()
            subG = nx.MultiDiGraph()

            # Add campaign phones and their connections
            for pid in list(phones_in_camp)[:20]:  # Limit for performance
                if f"phone:{pid}" in G:
                    subG.add_node(f"phone:{pid}", **G.nodes[f"phone:{pid}"])
                    for _, v, d in G.out_edges(f"phone:{pid}", data=True):
                        if v in G:
                            subG.add_node(v, **G.nodes[v])
                            subG.add_edge(f"phone:{pid}", v, **d)
                            if subG.number_of_nodes() > 100:
                                break

            # Render with PyVis
            net = Network(height="500px", width="100%", directed=True, bgcolor="#222222")
            net.set_options(json.dumps({"physics": {"barnesHut": {"gravitationalConstant": -3000}}}))

            color_map = {
                "Phone": "#4CAF50", "Device": "#2196F3", "IP": "#FF9800",
                "URL": "#E91E63", "Subscriber": "#9C27B0", "Call": "#607D8B",
            }

            for node, attrs in subG.nodes(data=True):
                ntype = attrs.get("node_type", "Unknown")
                is_phish = attrs.get("is_phishing", False)
                label = attrs.get("phone_id", attrs.get("device_id", attrs.get("ip_id", node.split(":")[-1])))
                color = "#FF0000" if is_phish else color_map.get(ntype, "#999999")
                shape = "dot" if ntype != "Call" else "diamond"
                net.add_node(node, label=label, color=color, shape=shape,
                             title=f"{ntype}: {node}\nPhishing: {is_phish}")

            for u, v, d in subG.edges(data=True):
                net.add_edge(u, v, title=d.get("edge_type", ""))

            # Save and display
            tmp_path = Path("outputs/graph_viz.html")
            tmp_path.parent.mkdir(parents=True, exist_ok=True)
            net.save_graph(str(tmp_path))
            st.components.v1.html(open(tmp_path).read(), height=520)

    elif viz_mode == "Shared Resources":
        st.markdown("Select a shared resource to see connected phones.")

        resource_type = st.selectbox("Resource Type", ["Devices", "IPs", "URLs"])

        if resource_type == "Devices":
            # Find devices used by multiple phones
            phone_device = pd.read_csv("data/raw/phone_device_links.csv")
            dev_counts = phone_device.groupby('device_id').size()
            shared_devs = dev_counts[dev_counts > 1].sort_values(ascending=False)
            selected = st.selectbox("Select Device", shared_devs.index.tolist()[:30])
            if selected:
                phones = phone_device[phone_device['device_id'] == selected]['phone_id'].tolist()
                st.markdown(f"**{selected}** used by **{len(phones)}** phones:")
                st.write(phones)

        elif resource_type == "IPs":
            phone_ip = pd.read_csv("data/raw/phone_ip_links.csv")
            ip_counts = phone_ip.groupby('ip_id').size()
            shared_ips = ip_counts[ip_counts > 1].sort_values(ascending=False)
            selected = st.selectbox("Select IP", shared_ips.index.tolist()[:30])
            if selected:
                phones = phone_ip[phone_ip['ip_id'] == selected]['phone_id'].tolist()
                st.markdown(f"**{selected}** used by **{len(phones)}** phones:")
                st.write(phones)

        elif resource_type == "URLs":
            phone_url = pd.read_csv("data/raw/phone_url_links.csv")
            url_counts = phone_url.groupby('url_id').size()
            shared_urls = url_counts[url_counts > 1].sort_values(ascending=False)
            selected = st.selectbox("Select URL", shared_urls.index.tolist()[:30])
            if selected:
                phones = phone_url[phone_url['url_id'] == selected]['phone_id'].tolist()
                st.markdown(f"**{selected}** visited by **{len(phones)}** phones:")
                st.write(phones)

    elif viz_mode == "Call Network":
        st.markdown("Visualize call patterns for selected phones.")

        phone_ids = st.text_area(
            "Enter Phone IDs (one per line)",
            "PHN-001161\nPHN-001842\nPHN-002116"
        )

        if st.button("Visualize"):
            phones = [p.strip() for p in phone_ids.strip().split("\n") if p.strip()]
            G = build_network()
            subG = nx.MultiDiGraph()

            for pid in phones:
                node_id = f"phone:{pid}"
                if node_id in G:
                    # Add outgoing calls
                    for _, v, d in G.out_edges(node_id, data=True):
                        if d.get("edge_type") == "SOURCE" and v in G:
                            subG.add_node(node_id, **G.nodes[node_id])
                            subG.add_node(v, **G.nodes[v])
                            # Find target
                            for _, t, td in G.out_edges(v, data=True):
                                if td.get("edge_type") == "TARGET" and t in G:
                                    subG.add_node(t, **G.nodes[t])
                                    subG.add_edge(node_id, v, **d)
                                    subG.add_edge(v, t, **td)

            if subG.number_of_nodes() > 0:
                net = Network(height="500px", width="100%", directed=True, bgcolor="#222222")
                color_map = {"Phone": "#4CAF50", "Call": "#607D8B"}
                for node, attrs in subG.nodes(data=True):
                    ntype = attrs.get("node_type", "Unknown")
                    is_phish = attrs.get("is_phishing", False)
                    label = attrs.get("phone_id", node.split(":")[-1])
                    color = "#FF0000" if is_phish else color_map.get(ntype, "#999999")
                    net.add_node(node, label=label, color=color,
                                 title=f"{ntype}: {node}\nPhishing: {is_phish}")
                for u, v, d in subG.edges(data=True):
                    net.add_edge(u, v, title=d.get("edge_type", ""))

                tmp_path = Path("outputs/call_network.html")
                net.save_graph(str(tmp_path))
                st.components.v1.html(open(tmp_path).read(), height=520)
            else:
                st.warning("No connections found for these phones.")

# ---------------------------------------------------------------------------
# Page: Explanations
# ---------------------------------------------------------------------------

elif page == "📝 Explanations":
    st.title("📝 Prediction Explanations")

    explanations = load_explanations()

    if not explanations:
        st.info("No explanations found. Run the explanation engine first:\n\n"
                "```python -m src.graphvishingnet.explanation.explain```")
    else:
        st.markdown(f"**{len(explanations)}** flagged predictions with explanations.")

        # Filter by min risk
        min_risk = st.slider("Minimum Risk Score", 0.0, 1.0, 0.5)
        filtered = [e for e in explanations if e["risk_score"] >= min_risk]

        st.markdown(f"Showing **{len(filtered)}** explanations above {min_risk:.0%} risk.")

        for exp in filtered:
            with st.expander(f"⚠️ {exp['node_id']} — Risk: {exp['risk_score']:.1%} ({exp['node_type']})", expanded=False):
                st.markdown(f"**Prediction:** {exp['prediction']} | **Confidence:** {exp['confidence']:.1%}")
                st.markdown(f"**Neighbors analyzed:** {exp['total_neighbors']}")
                st.markdown(f"**Summary:** {exp['summary']}")

                st.markdown("**Top Contributing Neighbors:**")
                for i, nb in enumerate(exp["top_contributing_neighbors"], 1):
                    st.markdown(
                        f"{i}. **{nb['node_id']}** ({nb['node_type']}) — "
                        f"Score: {nb['contribution_score']:.2f} | "
                        f"Risk: {nb['phishing_prob']:.1%} | "
                        f"{nb['reason']}"
                    )

# ---------------------------------------------------------------------------
# Page: Model Comparison
# ---------------------------------------------------------------------------

elif page == "📈 Model Comparison":
    st.title("📈 Model Comparison")

    results = load_results()

    if not results:
        st.info("No model results found. Train models first.")
    else:
        # Build comparison table
        rows = []
        for name, res in sorted(results.items()):
            if "test_metrics" in res:
                m = res["test_metrics"]
            elif "aggregate_test" in res:
                m = res["aggregate_test"]
            else:
                continue
            rows.append({
                "Model": name.replace("baseline_", "").replace("_", " ").title(),
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1 Score": m["f1"],
            })

        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df.set_index("Model"), use_container_width=True)

            # F1 comparison chart
            st.subheader("F1 Score Comparison")
            chart_data = df.set_index("Model")[["F1 Score"]]
            st.bar_chart(chart_data)

            # Per-type breakdown if available
            st.subheader("Per-Type F1 Scores")
            type_data = {}
            for name, res in sorted(results.items()):
                if "per_type" in res:
                    type_data[name] = res["per_type"]
                elif "test_metrics" in res and "per_type" in res.get("test_metrics", {}):
                    type_data[name] = res["test_metrics"]["per_type"]

            if type_data:
                type_rows = []
                types = ["Phone", "Device", "IP", "URL", "Subscriber"]
                for name, pt in type_data.items():
                    row = {"Model": name.replace("baseline_", "").replace("_", " ").title()}
                    for t in types:
                        if t in pt:
                            if isinstance(pt[t], dict):
                                row[t] = pt[t].get("test_metrics", {}).get("f1", pt[t].get("f1", 0))
                            else:
                                row[t] = pt[t]
                    type_rows.append(row)

                if type_rows:
                    type_df = pd.DataFrame(type_rows).set_index("Model")
                    st.dataframe(type_df, use_container_width=True)
                    st.bar_chart(type_df)

        # Confusion matrices
        st.subheader("Confusion Matrices")
        for name, res in sorted(results.items()):
            cm = None
            if "test_metrics" in res and "confusion_matrix" in res["test_metrics"]:
                cm = res["test_metrics"]["confusion_matrix"]
            elif "aggregate_test" in res and "confusion_matrix" in res["aggregate_test"]:
                cm = res["aggregate_test"]["confusion_matrix"]

            if cm:
                display_name = name.replace("baseline_", "").replace("_", " ").title()
                st.markdown(f"**{display_name}:**")
                cm_df = pd.DataFrame(cm, index=["Actual Legit", "Actual Phish"],
                                     columns=["Pred Legit", "Pred Phish"])
                st.dataframe(cm_df)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown("*GraphVishingNet — Academic Prototype*")
st.sidebar.markdown("*All data is synthetic*")
