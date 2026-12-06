import io
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest

from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="NetWatch | Network Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling ---------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #0b1020; color: #e8edf7; }
    [data-testid="stSidebar"] { background: #10172a; border-right: 1px solid #263149; }
    [data-testid="stSidebar"] * { color: #dce5f5; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.03em; }
    h1 { color: #f5f8ff; font-size: 2.35rem !important; }
    h2, h3 { color: #edf3ff; }
    p, label, .stMarkdown { color: #c1cbe0; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #151f35, #11192c);
        border: 1px solid #293753; padding: 16px 18px; border-radius: 16px;
    }
    div[data-testid="stMetricLabel"] { color: #93a5c6; }
    div[data-testid="stMetricValue"] { color: #f4f7ff; font-family: 'Space Grotesk', sans-serif; }
    div[data-testid="stMetricDelta"] { color: #7fe0bc; }
    .hero {
        background: radial-gradient(circle at 85% 20%, #203f6b 0, #172743 28%, #11192c 70%);
        border: 1px solid #304363; border-radius: 22px; padding: 28px 30px;
        margin: 4px 0 22px 0;
    }
    .eyebrow { color: #7fe0bc; font-weight: 700; font-size: .76rem; letter-spacing: .16em; text-transform: uppercase; }
    .hero h1 { margin: 8px 0 6px 0; }
    .hero p { color: #b7c6df; max-width: 780px; margin-bottom: 0; }
    .pill {
        display: inline-block; border: 1px solid #315b63; background: #16343b;
        color: #8de8d0; border-radius: 999px; padding: 5px 10px; font-size: .76rem; font-weight: 600;
    }
    .section-note { color: #8fa0bf; font-size: .9rem; }
    .small-card { background: #121b2e; border: 1px solid #293753; border-radius: 14px; padding: 16px; }
    .small-card h4 { color: #edf3ff; margin: 0 0 6px 0; }
    .small-card p { margin: 0; color: #9eafcb; font-size: .9rem; }
    div[data-testid="stDataFrame"] { border: 1px solid #293753; border-radius: 12px; overflow: hidden; }
    .stButton button, .stDownloadButton button {
        border-radius: 10px; border: 1px solid #3c587b; font-weight: 600;
    }
    .stButton button[kind="primary"] { background: #5ee0b5; color: #071c1a; border: none; }
    hr { border-color: #263149; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Data ------------------------------------------
FEATURES = [
    "Flow_Duration", "Total_Fwd_Packets", "Total_Backward_Packets",
    "Total_Length_Fwd_Packets", "Total_Length_Backward_Packets",
    "Flow_Bytes_s", "Flow_Packets_s", "Destination_Port",
]
LABEL_CANDIDATES = ["Label", "label", "Class", "class", "Attack", "attack"]
TIME_CANDIDATES = ["Timestamp", "timestamp", "Time", "time", "Flow_Start"]

@st.cache_data
def make_demo_data(n=650, seed=17):
    rng = np.random.default_rng(seed)
    normal_n = int(n * .91)
    unusual_n = n - normal_n

    normal = pd.DataFrame({
        "Flow_Duration": rng.lognormal(7.0, .65, normal_n).clip(20, 50000),
        "Total_Fwd_Packets": rng.poisson(14, normal_n) + 1,
        "Total_Backward_Packets": rng.poisson(10, normal_n) + 1,
        "Total_Length_Fwd_Packets": rng.lognormal(7.1, .7, normal_n).clip(40, 100000),
        "Total_Length_Backward_Packets": rng.lognormal(6.8, .7, normal_n).clip(40, 80000),
        "Flow_Bytes_s": rng.lognormal(8.1, .7, normal_n).clip(10, 300000),
        "Flow_Packets_s": rng.lognormal(1.8, .6, normal_n).clip(.1, 1000),
        "Destination_Port": rng.choice([53, 80, 123, 443, 8080], normal_n, p=[.08,.2,.08,.56,.08]),
    })
    unusual = pd.DataFrame({
        "Flow_Duration": rng.choice([rng.uniform(1, 80, unusual_n), rng.uniform(80000, 300000, unusual_n)]).reshape(-1)[:unusual_n],
        "Total_Fwd_Packets": rng.integers(90, 900, unusual_n),
        "Total_Backward_Packets": rng.integers(0, 5, unusual_n),
        "Total_Length_Fwd_Packets": rng.uniform(100000, 900000, unusual_n),
        "Total_Length_Backward_Packets": rng.uniform(0, 1000, unusual_n),
        "Flow_Bytes_s": rng.uniform(400000, 3000000, unusual_n),
        "Flow_Packets_s": rng.uniform(500, 8000, unusual_n),
        "Destination_Port": rng.choice([21, 22, 23, 445, 3389, 4444, 8080], unusual_n),
    })
    data = pd.concat([normal, unusual], ignore_index=True)
    data = data.sample(frac=1, random_state=seed).reset_index(drop=True)
    data.insert(0, "Timestamp", pd.date_range(end=pd.Timestamp.now().floor("min"), periods=len(data), freq="min").astype(str))
    data.insert(1, "Source_IP", [f"192.168.1.{int(x)}" for x in rng.integers(2, 245, len(data))])
    data.insert(2, "Destination_IP", [f"10.0.0.{int(x)}" for x in rng.integers(2, 245, len(data))])
    data.insert(3, "Protocol", rng.choice(["TCP", "UDP", "ICMP"], len(data), p=[.78, .19, .03]))
    data["Label"] = "BENIGN"
    # Demo labels are intentionally synthetic and only used to make the sample understandable.
    high = (
        (data["Flow_Bytes_s"] > 350000)
        | (data["Flow_Packets_s"] > 450)
        | (data["Total_Fwd_Packets"] > 80)
    )
    data.loc[high, "Label"] = "SYNTHETIC_SUSPICIOUS_EXAMPLE"
    return data

def numeric_feature_map(df):
    """Map common dataset headers to the app's standard feature names."""
    lower_to_original = {str(c).strip().lower(): c for c in df.columns}
    aliases = {
        "Flow_Duration": ["flow_duration", "flow duration", "duration"],
        "Total_Fwd_Packets": ["total_fwd_packets", "total fwd packets", "tot_fwd_pkts", "total_forward_packets"],
        "Total_Backward_Packets": ["total_backward_packets", "total_bwd_packets", "total backward packets", "tot_bwd_pkts"],
        "Total_Length_Fwd_Packets": ["total_length_of_fwd_packets", "total_length_fwd_packets", "total length of fwd packets", "totlen_fwd_pkts"],
        "Total_Length_Backward_Packets": ["total_length_of_bwd_packets", "total_length_backward_packets", "total length of bwd packets", "totlen_bwd_pkts"],
        "Flow_Bytes_s": ["flow_bytes_s", "flow bytes/s", "flow_bytes/s", "flow bytes s"],
        "Flow_Packets_s": ["flow_packets_s", "flow packets/s", "flow_packets/s", "flow packets s"],
        "Destination_Port": ["destination_port", "destination port", "dst_port", "destination port number"],
    }
    rename = {}
    for standard, candidates in aliases.items():
        for candidate in candidates:
            if candidate in lower_to_original:
                rename[lower_to_original[candidate]] = standard
                break
    return df.rename(columns=rename)



def packets_to_flows(packets):
    """Convert captured TCP/UDP packets into basic network-flow features."""
    from collections import defaultdict
    import pandas as pd
    from scapy.all import IP, IPv6, TCP, UDP

    flows = {}

    for packet in packets:
        if IP in packet:
            src_ip = packet[IP].src
            dst_ip = packet[IP].dst
        elif IPv6 in packet:
            src_ip = packet[IPv6].src
            dst_ip = packet[IPv6].dst
        else:
            continue

        if TCP in packet:
            src_port = int(packet[TCP].sport)
            dst_port = int(packet[TCP].dport)
            protocol = "TCP"
        elif UDP in packet:
            src_port = int(packet[UDP].sport)
            dst_port = int(packet[UDP].dport)
            protocol = "UDP"
        else:
            continue

        source = (src_ip, src_port)
        destination = (dst_ip, dst_port)
        endpoints = sorted([source, destination])
        key = (protocol, endpoints[0], endpoints[1])

        if key not in flows:
            flows[key] = {
                "times": [],
                "fwd_packets": 0,
                "bwd_packets": 0,
                "fwd_bytes": 0,
                "bwd_bytes": 0,
            }

        flow = flows[key]
        flow["times"].append(float(packet.time))
        packet_size = len(packet)

        # Keep the endpoint ordering consistent within each bidirectional flow.
        if source == endpoints[0]:
            flow["fwd_packets"] += 1
            flow["fwd_bytes"] += packet_size
        else:
            flow["bwd_packets"] += 1
            flow["bwd_bytes"] += packet_size

    rows = []

    for key, flow in flows.items():
        times = flow["times"]
        duration_seconds = max(times) - min(times)
        total_packets = flow["fwd_packets"] + flow["bwd_packets"]
        total_bytes = flow["fwd_bytes"] + flow["bwd_bytes"]

        # Avoid misleading extreme rates when only one timestamp is available.
        if duration_seconds > 0:
            bytes_per_second = total_bytes / duration_seconds
            packets_per_second = total_packets / duration_seconds
        else:
            bytes_per_second = 0
            packets_per_second = 0

        rows.append({
            "Flow_Duration": duration_seconds * 1_000_000,
            "Total_Fwd_Packets": flow["fwd_packets"],
            "Total_Backward_Packets": flow["bwd_packets"],
            "Total_Length_Fwd_Packets": flow["fwd_bytes"],
            "Total_Length_Backward_Packets": flow["bwd_bytes"],
            "Flow_Bytes_s": bytes_per_second,
            "Flow_Packets_s": packets_per_second,
            "Destination_Port": key[2][1],
            "Source_IP": key[1][0],
            "Destination_IP": key[2][0],
            "Protocol": key[0],
        })

    return pd.DataFrame(rows)

def run_detection(df, contamination):
    df = numeric_feature_map(df.copy())
    feature_cols = [c for c in FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(feature_cols) < 2:
        raise ValueError(
            "I couldn't find at least two usable numeric traffic features. "
            "Try a CSV containing columns such as Flow Duration, Total Fwd Packets, "
            "Flow Bytes/s, Flow Packets/s, or Destination Port."
        )
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    valid = X.notna().all(axis=1)
    if valid.sum() < 10:
        raise ValueError("At least 10 usable traffic rows are needed for detection.")
    X_valid = X.loc[valid].copy()
    # Keep the model from being dominated by features measured on very different scales.
    X_valid = X_valid.clip(lower=X_valid.quantile(.01), upper=X_valid.quantile(.99), axis=1)
    X_valid = X_valid.fillna(X_valid.median())
    model = IsolationForest(
        n_estimators=160,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_valid)
    pred = model.predict(X_valid)
    scores = -model.score_samples(X_valid)
    out = df.loc[valid].copy()
    out["Anomaly"] = np.where(pred == -1, "Suspicious", "Normal")
    out["Risk_Score"] = np.round(100 * (scores - scores.min()) / (scores.max() - scores.min() + 1e-9), 1)
    out["Detection_Note"] = np.where(
        out["Anomaly"].eq("Suspicious"),
        "Flagged by anomaly model — investigate context",
        "No anomaly flagged by current model",
    )
    return out, feature_cols

# ----------------------------- Sidebar ---------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ NetWatch")
    st.caption("NETWORK SECURITY CONSOLE")
    st.markdown("---")
    page = st.radio(
    "NAVIGATION",
    [
        "Overview",
        "Traffic Explorer",
        "Alerts & Investigation",
        "Live Monitoring",
        "Reports & Export",
        "About the Project",
    ],
    label_visibility="visible",
   )
    st.markdown("---")
    st.markdown("**DATA SOURCE**")
    source_choice = st.radio("Choose input", ["Demo data", "Upload CSV"], label_visibility="collapsed")
    uploaded_file = None
    if source_choice == "Upload CSV":
        uploaded_file = st.file_uploader("Upload a network-flow CSV", type=["csv"])
    st.markdown("---")
    st.markdown('<span class="pill">LIVE CAPTURE AVAILABLE</span>', unsafe_allow_html=True)
    st.caption("Live packet capture is available. Live anomaly detection is still under development.")
    st.caption("NetWatch · Student project prototype")

# ----------------------------- Load and detect -------------------------------
if source_choice == "Upload CSV" and uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file, low_memory=False)
        data_source_name = uploaded_file.name
    except Exception as exc:
        st.error(f"Could not read that CSV file: {exc}")
        st.stop()
elif source_choice == "Upload CSV":
    raw_df = None
    data_source_name = "No file uploaded"
else:
    raw_df = make_demo_data()
    data_source_name = "Built-in synthetic demo data"

if raw_df is not None:
    try:
        result_df, used_features = run_detection(raw_df, contamination=0.08)
        detection_error = None
    except Exception as exc:
        result_df, used_features, detection_error = None, [], str(exc)
else:
    result_df, used_features, detection_error = None, [], None

# ----------------------------- Header ----------------------------------------
st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">Security analytics / Offline analysis</div>
      <h1>Network Anomaly Detection</h1>
      <p>Understand your traffic. Surface unusual behavior. Investigate with context.
      A student-built monitoring workspace for exploring network-flow data.</p>
      <div style="margin-top:16px"><span class="pill">● ANALYSIS WORKSPACE</span>
      &nbsp; <span style="color:#93a5c6;font-size:.82rem">Source: {data_source_name}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if raw_df is None:
    st.info("Upload a CSV file from the sidebar, or switch to Demo data to explore the interface.")
    st.markdown("### What you'll see here")
    cols = st.columns(3)
    cards = [
        ("Traffic overview", "Flow volume, protocol mix and traffic patterns."),
        ("Anomaly alerts", "Records flagged for further investigation."),
        ("Exportable evidence", "Download filtered records and a short analysis summary."),
    ]
    for col, (title, desc) in zip(cols, cards):
        with col:
            st.markdown(f'<div class="small-card"><h4>{title}</h4><p>{desc}</p></div>', unsafe_allow_html=True)
    st.stop()

if detection_error:
    st.error(f"Detection could not run: {detection_error}")
    st.markdown("**CSV checklist:** use a header row, include at least two numeric traffic features, and remove explanatory title rows above the column names.")
    st.stop()

df = result_df.copy()
anomaly_df = df[df["Anomaly"] == "Suspicious"].copy()
normal_df = df[df["Anomaly"] == "Normal"].copy()
protocol_col = next((c for c in df.columns if c.lower() == "protocol"), None)
source_ip_col = next((c for c in df.columns if c.lower() in ["source_ip", "src_ip", "source ip"]), None)
dest_ip_col = next((c for c in df.columns if c.lower() in ["destination_ip", "dst_ip", "destination ip"]), None)
time_col = next((c for c in df.columns if c in TIME_CANDIDATES), None)

# ----------------------------- Pages -----------------------------------------
if page == "Overview":
    st.subheader("Environment overview")
    st.markdown('<p class="section-note">A quick view of the selected dataset and the latest model run.</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flows analyzed", f"{len(df):,}")
    c2.metric("Flagged as suspicious", f"{len(anomaly_df):,}", f"{len(anomaly_df)/max(len(df),1):.1%} of usable flows")
    c3.metric("Normal flows", f"{len(normal_df):,}")
    c4.metric("Features used", len(used_features))
    left, right = st.columns([1.45, 1])
    with left:
        st.markdown("### Traffic activity")
        chart_df = df.copy()
        if time_col:
            chart_df["_time"] = pd.to_datetime(chart_df[time_col], errors="coerce")
            chart_df = chart_df.dropna(subset=["_time"]).sort_values("_time")
            if not chart_df.empty:
                chart_df = chart_df.set_index("_time").resample("15min").size().reset_index(name="Flows")
                fig = px.line(chart_df, x="_time", y="Flows", template="plotly_dark")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=20,b=10), xaxis_title="", yaxis_title="Flows per 15 min")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Time column found, but values could not be interpreted as timestamps.")
        else:
            plot_col = "Flow_Bytes_s" if "Flow_Bytes_s" in df.columns else used_features[0]
            plot_data = df[[plot_col, "Anomaly"]].copy()
            plot_data[plot_col] = pd.to_numeric(plot_data[plot_col], errors="coerce")
            fig = px.histogram(plot_data, x=plot_col, color="Anomaly", nbins=35, template="plotly_dark", opacity=.85)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=20,b=10), xaxis_title=plot_col, yaxis_title="Number of flows", legend_title="")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("### Detection breakdown")
        fig = px.pie(
            names=["Normal", "Suspicious"],
            values=[len(normal_df), len(anomaly_df)],
            hole=.68,
            color=["Normal", "Suspicious"],
            color_discrete_map={"Normal": "#5ee0b5", "Suspicious": "#ff6b7a"},
            template="plotly_dark",
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=5,r=5,t=20,b=5), showlegend=True, legend_title="")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f'<div class="small-card"><h4>Current model</h4><p>Isolation Forest · {len(used_features)} numeric features · Offline CSV analysis</p></div>', unsafe_allow_html=True)
    st.markdown("### Latest flagged records")
    show_cols = [c for c in ["Timestamp", "Source_IP", "Destination_IP", "Destination_Port", "Protocol", "Flow_Bytes_s", "Flow_Packets_s", "Anomaly", "Risk_Score"] if c in anomaly_df.columns]
    if anomaly_df.empty:
        st.success("No records were flagged by this model run. This does not prove the traffic is safe.")
    else:
        st.dataframe(anomaly_df[show_cols].sort_values("Risk_Score", ascending=False).head(8), use_container_width=True, hide_index=True)
    st.caption("Risk scores are relative scores for ranking records in this run, not calibrated probabilities of an attack.")

elif page == "Traffic Explorer":
    st.subheader("Traffic explorer")
    st.markdown('<p class="section-note">Search and filter the traffic records used in this analysis.</p>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1, 1, 1.4])
    with f1:
        anomaly_filter = st.selectbox("Detection status", ["All", "Normal", "Suspicious"])
    with f2:
        protocols = sorted(df[protocol_col].dropna().astype(str).unique()) if protocol_col else []
        selected_protocol = st.selectbox("Protocol", ["All"] + protocols) if protocols else "All"
    with f3:
        search = st.text_input("Search records", placeholder="Search IP, port, protocol…")
    filtered = df.copy()
    if anomaly_filter != "All":
        filtered = filtered[filtered["Anomaly"] == anomaly_filter]
    if protocol_col and selected_protocol != "All":
        filtered = filtered[filtered[protocol_col].astype(str) == selected_protocol]
    if search.strip():
        mask = filtered.astype(str).apply(lambda col: col.str.contains(search.strip(), case=False, na=False)).any(axis=1)
        filtered = filtered[mask]
    st.caption(f"Showing {len(filtered):,} of {len(df):,} usable flows")
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=480)
    st.download_button("Download filtered traffic CSV", filtered.to_csv(index=False).encode("utf-8"), "filtered_traffic.csv", "text/csv", type="primary")

elif page == "Alerts & Investigation":
    st.subheader("Alerts & investigation")
    st.markdown('<p class="section-note">Prioritize records flagged by the model, then inspect the supporting traffic fields.</p>', unsafe_allow_html=True)
    if anomaly_df.empty:
        st.success("No records were flagged in this run. Try another dataset or review the model settings.")
    else:
        min_score = st.slider("Minimum risk score", 0, 100, 0)
        alerts = anomaly_df[anomaly_df["Risk_Score"] >= min_score].sort_values("Risk_Score", ascending=False)
        st.markdown(f"**{len(alerts):,} alerts** meet your current filter.")
        display_cols = [c for c in ["Risk_Score", "Timestamp", "Source_IP", "Destination_IP", "Destination_Port", "Protocol", "Flow_Duration", "Total_Fwd_Packets", "Flow_Bytes_s", "Flow_Packets_s", "Detection_Note"] if c in alerts.columns]
        st.dataframe(alerts[display_cols], use_container_width=True, hide_index=True, height=350)
        st.markdown("### Investigate one record")
        options = alerts.index.tolist()
        chosen = st.selectbox("Choose an alert", options, format_func=lambda i: f"Record {i} · risk score {alerts.loc[i, 'Risk_Score']:.1f}")
        record = df.loc[chosen]
        detail_cols = st.columns(3)
        detail_cols[0].metric("Risk score", f"{record['Risk_Score']:.1f}/100")
        detail_cols[1].metric("Detection result", str(record["Anomaly"]))
        detail_cols[2].metric("Record number", str(chosen))
        st.write("**Observed fields**")
        st.json({str(k): (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in record.drop(labels=["Anomaly", "Risk_Score", "Detection_Note"]).items()})
        st.warning("Investigation reminder: this record was flagged as unusual, not confirmed malicious. Check the source, destination, timing and surrounding activity before drawing a conclusion.")
        report = pd.DataFrame([{
            "record_index": int(chosen),
            "risk_score": float(record["Risk_Score"]),
            "status": str(record["Anomaly"]),
            "analyst_note": "Needs manual investigation; anomaly model output is not proof of an attack.",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }])
        st.download_button("Export this investigation note", report.to_csv(index=False).encode("utf-8"), f"investigation_{chosen}.csv", "text/csv")



elif page == "Live Monitoring":
    if "live_flows" not in st.session_state:
        st.session_state.live_flows = None

    if "live_packet_rows" not in st.session_state:
        st.session_state.live_packet_rows = None

    if "live_analysis" not in st.session_state:
        st.session_state.live_analysis = None

    st.subheader("Live Network Monitoring")
    st.markdown(
        "Capture packet metadata from your own computer's Wi-Fi connection."
    )

    st.warning(
        "Live anomaly analysis is experimental. Results are not confirmed attacks."
    )

    if st.button("Capture Packets"):
        from scapy.all import sniff

        try:
            with st.spinner("Capturing packets for 10 seconds..."):
                packets = sniff(
                    iface="Intel(R) Wi-Fi 6 AX201 160MHz",
                    timeout=10,
                    store=True,
                )

            st.success(f"Packets captured: {len(packets)}")

            if packets:
                packet_rows = []

                for packet in packets:
                    packet_rows.append({
                        "Summary": packet.summary(),
                        "Protocol": (
                            "TCP" if packet.haslayer("TCP")
                            else "UDP" if packet.haslayer("UDP")
                            else "ICMP" if packet.haslayer("ICMP")
                            else "Other"
                        ),
                        "Source IP": (
                            packet["IP"].src if packet.haslayer("IP")
                            else packet["IPv6"].src if packet.haslayer("IPv6")
                            else "N/A"
                        ),
                        "Destination IP": (
                            packet["IP"].dst if packet.haslayer("IP")
                            else packet["IPv6"].dst if packet.haslayer("IPv6")
                            else "N/A"
                        ),
                    })

                st.session_state.live_packet_rows = packet_rows
                st.session_state.live_flows = packets_to_flows(packets)
                st.session_state.live_analysis = None

            else:
                st.session_state.live_packet_rows = None
                st.session_state.live_flows = None
                st.session_state.live_analysis = None
                st.info("No packets captured. Try again while using the network.")

        except Exception as exc:
            st.error(f"Live monitoring failed: {exc}")

    # Display previously captured packets.
    if st.session_state.live_packet_rows is not None:
        st.subheader("Captured Packets")
        st.dataframe(
            st.session_state.live_packet_rows,
            use_container_width=True,
        )

    # Display previously created flows.
    flows_df = st.session_state.live_flows

    if flows_df is not None and not flows_df.empty:
        st.subheader("Grouped Network Flows")
        st.success(f"Network flows created: {len(flows_df)}")
        st.dataframe(flows_df, use_container_width=True)

        if len(flows_df) >= 10:
            if st.button("Analyze Live Flows (Experimental)"):
                try:
                    analysis_df, _ = run_detection(
                        flows_df,
                        contamination=0.08,
                    )
                    st.session_state.live_analysis = analysis_df

                except Exception as exc:
                    st.error(f"Live flow analysis failed: {exc}")
        else:
            st.info("At least 10 live flows are needed for experimental analysis.")

        # Display analysis results after the button click.
        if st.session_state.live_analysis is not None:
            st.subheader("Experimental Flow Analysis")
            st.dataframe(
                st.session_state.live_analysis,
                use_container_width=True,
            )
            st.warning(
                "These labels show unusual flows relative to this capture. "
                "They are not verified attack verdicts."
            )

    elif st.session_state.live_flows is not None:
        st.info("No TCP/UDP flows could be created from this capture.")

elif page == "Reports & Export":
    st.subheader("Reports & export")
    st.markdown('<p class="section-note">Export the results from the current analysis run.</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Usable records", len(df))
    c2.metric("Flagged records", len(anomaly_df))
    c3.metric("Flag rate", f"{len(anomaly_df)/max(len(df),1):.1%}")
    summary = pd.DataFrame([{
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": data_source_name,
        "records_analyzed": len(df),
        "records_flagged": len(anomaly_df),
        "flag_rate": round(len(anomaly_df)/max(len(df),1), 4),
        "model": "IsolationForest",
        "features_used": ", ".join(used_features),
        "note": "Flags indicate unusual patterns, not confirmed attacks. Scores are relative within this run.",
    }])
    st.markdown("### Export options")
    st.download_button("Download full analysis CSV", df.to_csv(index=False).encode("utf-8"), "network_analysis_results.csv", "text/csv", type="primary")
    st.download_button("Download flagged records CSV", anomaly_df.to_csv(index=False).encode("utf-8"), "suspicious_records.csv", "text/csv")
    st.download_button("Download analysis summary CSV", summary.to_csv(index=False).encode("utf-8"), "analysis_summary.csv", "text/csv")
    st.markdown("### Run summary")
    st.dataframe(summary, use_container_width=True, hide_index=True)

elif page == "About the Project":
    st.subheader("About NetWatch")
    st.markdown(
        """
        NetWatch is a student project prototype for exploring network-flow data and identifying records
        that differ from common patterns in the selected dataset.

        **Current capabilities**
        - Offline CSV upload and built-in synthetic demo data
        - Automatic selection of supported numeric traffic features
        - Isolation Forest anomaly detection
        - Traffic overview, record filtering, alert review and CSV exports

        **Not yet implemented**
        - Live packet capture
        - Automatic blocking or response actions
        - User accounts or multi-user access
        - Validated attack classification or production monitoring
        """
    )
    st.markdown("### How the detection works")
    st.write("The model looks for records that are relatively unusual across the selected numeric traffic features. The contamination setting is currently fixed at 8% in this prototype. This is a model setting, not a measured real-world attack rate.")
    st.markdown("### Important limitations")
    st.warning("The built-in demo data is synthetic and includes artificial patterns for interface testing. Demo results are not evidence of real attack detection. Public datasets may also contain mislabeled or environment-specific traffic. Validate the model before making security decisions.")
    st.markdown("### Planned next steps")
    st.write("1. Test on a labeled public dataset. 2. Compare results with known labels. 3. Add documented model settings. 4. Build live monitoring in an authorized lab after the offline pipeline is stable.")
    st.markdown("### Detection features used in this run")
    st.write(", ".join(used_features))
    st.markdown("### Project status")
    st.info("Prototype · Offline analysis · Live monitoring planned")
