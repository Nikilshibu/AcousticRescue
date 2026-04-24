# ============================================
# ACOUSTIC RESCUE - Professional Dashboard
# Version 2.0 - Full Pipeline Integration
# ============================================

import streamlit as st
import numpy as np
import tempfile
import os
from src.pipeline.fast_pipeline import FastPipeline as MasterPipeline
from src.utils.config import APP_VERSION

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(
    page_title="AcousticRescue",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# STYLING
# ============================================
st.markdown("""
<style>
    .stApp { background-color: #0a0f1e; color: #ffffff; }
    [data-testid="stSidebar"] {
        background-color: #0d1428;
        border-right: 1px solid #00d4ff33;
    }
    .rescue-card {
        background: #0d1428;
        border: 1px solid #00d4ff33;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .alert-critical {
        background: #1a0000;
        border: 2px solid #ff4444;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .alert-warning {
        background: #1a0d00;
        border: 2px solid #ff8800;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .alert-safe {
        background: #001a0d;
        border: 2px solid #00ff88;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .stage-card {
        background: #0a1520;
        border-left: 3px solid #00d4ff;
        padding: 8px 12px;
        margin: 4px 0;
        border-radius: 0 6px 6px 0;
        font-size: 13px;
    }
    .stage-card-done {
        border-left-color: #00ff88;
    }
    h1, h2, h3 { color: #00d4ff !important; }
    [data-testid="stMetricLabel"] { color: #00d4ff !important; }
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff22, #0066ff22);
        border: 1px solid #00d4ff;
        color: #00d4ff;
        border-radius: 6px;
        font-weight: bold;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #00d4ff44, #0066ff44);
        color: #ffffff;
    }
    hr { border-color: #00d4ff22; }
</style>
""", unsafe_allow_html=True)


# ============================================
# LOAD PIPELINE (cached)
# ============================================
@st.cache_resource
def load_pipeline():
    return MasterPipeline()

pipeline = load_pipeline()
# Prewarm pipeline so first user run is fast
@st.cache_resource
def prewarm_pipeline():
    import numpy as np
    dummy = np.random.randn(22050).astype(np.float32)
    pipeline.run(dummy)
    return True

prewarm_pipeline()

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding:10px 0;'>
        <h2 style='color:#00d4ff; margin:0;'>🚨 AcousticRescue</h2>
        <p style='color:#888; font-size:12px; margin:4px 0;'>
            v{APP_VERSION} — Emergency Situational Awareness
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # Environment hint
    st.markdown("**🌍 Environment Hint**")
    user_hint = st.text_input(
        "Optional: describe the space",
        placeholder="e.g. fire, warehouse, corridor...",
        help="Helps the router select the best expert model"
    )

    st.divider()
    st.markdown("**⚙️ Settings**")
    fire_mode = st.toggle("🔥 Fire Mode", value=False)
    show_passes = st.toggle(
        "🔬 Show Analysis Passes", value=True
    )
    show_timing = st.toggle("⏱️ Show Stage Timing", value=False)
    fast_mode = st.toggle("⚡ Fast Mode", value=True)

    st.markdown("---")
    st.markdown("#### 🎙️ Noise Calibration")

    noise_mode = st.radio(
        "Background Noise Handling",
        ["Auto (use start of audio)", "Manual calibration"],
        index=0
    )

    noise_audio_data = None
    if noise_mode == "Manual calibration":
        st.caption("Upload 2-3 seconds of background noise only (no voices)")
        noise_file = st.file_uploader(
            "Background noise sample",
            type=["wav", "flac", "ogg"],
            key="noise_file"
        )
        if noise_file:
            import librosa, io
            noise_bytes = noise_file.read()
            noise_audio_data, _ = librosa.load(
                io.BytesIO(noise_bytes), sr=44100
            )
            st.success(f"✅ Noise profile ready ({len(noise_audio_data)/44100:.1f}s)")

        if st.button("🗑️ Clear Noise Profile"):
            pipeline.noise_profiler.clear_profile()
            st.success("Profile cleared")

# Show current profile status
    profile_info = pipeline.noise_profiler.get_profile_info()
    if profile_info["has_profile"]:
        st.caption(f"📊 Active: {profile_info['message']}")
    st.divider()
    st.markdown("**🎙️ Source**")
    source_name = st.text_input("Source Label", "Mic Array")
    source_x = st.slider("X (m)", 0.0, 20.0, 5.0)
    source_y = st.slider("Y (m)", 0.0, 10.0, 3.0)
    source_z = st.slider("Z (m)", 0.0, 3.0, 1.0)

    st.divider()
    st.markdown("**🧪 Simulation**")
    use_sim = st.toggle("Use Simulated Room", False)
    if use_sim:
        sim_l = st.slider("Length (m)", 3.0, 30.0, 8.5)
        sim_w = st.slider("Width (m)", 3.0, 15.0, 5.0)
        sim_h = st.slider("Height (m)", 2.0, 5.0, 3.0)

    st.divider()
    st.caption(
        "Every detection is physically verified. "
        "No guesses. No false hope."
    )


# ============================================
# HEADER
# ============================================
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("""
    <h1 style='margin:0;'>🚨 AcousticRescue</h1>
    <p style='color:#888; margin:0;'>
        Adaptive Acoustic Intelligence —
        Emergency Situational Awareness System
    </p>
    """, unsafe_allow_html=True)
with col2:
    st.markdown("""
    <div style='text-align:right; padding-top:10px;'>
        <span style='color:#00ff88; font-size:12px;'>
            ● SYSTEM ONLINE
        </span>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ============================================
# INPUT
# ============================================
st.markdown("### 📁 Audio Input")
c1, c2 = st.columns([2, 1])

with c1:
    uploaded = st.file_uploader(
        "Upload audio (WAV, FLAC, OGG)",
        type=["wav", "flac", "ogg"]
    )
with c2:
    st.markdown("""
    <div class='rescue-card'>
        <p style='color:#888; font-size:12px; margin:0;'>
            <b style='color:#00d4ff;'>Requirements:</b><br>
            • Duration: 0.5s minimum<br>
            • SNR: 8dB minimum<br>
            • Format: WAV/FLAC/OGG<br><br>
            <b style='color:#00d4ff;'>Pipeline stages:</b><br>
            Environment → Expert Model<br>
            → Active Analysis → Refine<br>
            → Geometry → Score → Render
        </p>
    </div>
    """, unsafe_allow_html=True)

run = st.button(
    "🔍 RUN ACOUSTIC ANALYSIS",
    use_container_width=True
)

# ============================================
# ANALYSIS
# ============================================
if run:
    if not uploaded and not use_sim:
        st.error("Upload audio or enable Simulation.")
        st.stop()

    # Progress display
    progress = st.progress(0, "Initializing...")
    stage_display = st.empty()

    try:
        progress.progress(10, "Preprocessing...")

        if use_sim:
            stage_display.info(
                "🧪 Running room simulation..."
            )
            result = pipeline.run_simulation(
                room_dims=[sim_l, sim_w, sim_h],
                source_pos=[source_x, source_y, source_z],
                source_name=source_name,
                user_hint=user_hint or None
            )
        else:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".wav"
            ) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name

            progress.progress(20, "Loading audio...")
            pre = pipeline.preprocessor.process(tmp_path)
            os.unlink(tmp_path)

            if not pre["success"]:
                progress.empty()
                stage_display.empty()
                st.error(f"⚠️ {pre['reason']}")
                st.stop()

            audio = pre["audio"]

            progress.progress(30, "Classifying environment...")
            stage_display.info(
                "🌍 Classifying acoustic environment..."
            )

            progress.progress(50, "Running analysis passes...")
            stage_display.info(
                "🔬 Running iterative analysis..."
            )

            result = pipeline.run(
                audio=audio,
                user_hint=user_hint or None,
                source_pos=[source_x, source_y, source_z],
                source_name=source_name,
                fire_mode=fire_mode,
                fast_mode=fast_mode,
                noise_audio=noise_audio_data
            )

        progress.progress(90, "Building visualization...")
        stage_display.info("🗺️ Rendering 3D map...")

        progress.progress(100, "Complete!")
        stage_display.empty()
        progress.empty()

        # ============================================
        # RESULTS
        # ============================================
        st.divider()
        st.markdown("## 📊 Analysis Results")

        # Alert banner
        scored = result["scored"]
        alert = scored.get("alert_level", "NONE")
        summary = scored.get("summary", "")

        if alert == "CRITICAL":
            st.markdown(f"""
            <div class='alert-critical'>
                <h3 style='color:#ff4444; margin:0;'>
                    {summary}
                </h3>
            </div>
            """, unsafe_allow_html=True)
        elif alert == "WARNING":
            st.markdown(f"""
            <div class='alert-warning'>
                <h3 style='color:#ff8800; margin:0;'>
                    {summary}
                </h3>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='rescue-card'>
                <h3 style='color:#888; margin:0;'>{summary}</h3>
            </div>
            """, unsafe_allow_html=True)

        # Environment + Expert row
        env = result["environment"]
        expert = result["expert_info"]

        ec1, ec2, ec3, ec4 = st.columns(4)
        with ec1:
            st.markdown(f"""
            <div class='rescue-card'>
                <p style='color:#00d4ff; margin:0; font-size:12px;'>
                    ENVIRONMENT
                </p>
                <p style='margin:4px 0; font-size:18px;'>
                    {env['icon']} {env['label']}
                </p>
                <p style='color:#888; margin:0; font-size:11px;'>
                    {env['confidence']*100:.0f}% confidence
                </p>
            </div>
            """, unsafe_allow_html=True)
        with ec2:
            st.markdown(f"""
            <div class='rescue-card'>
                <p style='color:#00d4ff; margin:0; font-size:12px;'>
                    EXPERT MODEL
                </p>
                <p style='margin:4px 0; font-size:14px;'>
                    🤖 {expert['label']}
                </p>
                <p style='color:#888; margin:0; font-size:11px;'>
                    {expert['frequency_range']}
                </p>
            </div>
            """, unsafe_allow_html=True)
        with ec3:
            refined = result["refined_analysis"]
            st.markdown(f"""
            <div class='rescue-card'>
                <p style='color:#00d4ff; margin:0; font-size:12px;'>
                    ANALYSIS PASSES
                </p>
                <p style='margin:4px 0; font-size:24px;'>
                    {refined['passes_completed']}
                </p>
                <p style='color:#888; margin:0; font-size:11px;'>
                    {refined['stop_reason'][:40]}...
                </p>
            </div>
            """, unsafe_allow_html=True)
        with ec4:
            st.markdown(f"""
            <div class='rescue-card'>
                <p style='color:#00d4ff; margin:0; font-size:12px;'>
                    TOTAL TIME
                </p>
                <p style='margin:4px 0; font-size:24px;'>
                    {result['total_time_ms']:.0f}ms
                </p>
                <p style='color:#888; margin:0; font-size:11px;'>
                    {len(result['progress_log'])} pipeline stages
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Metrics row
        st.divider()
        m1, m2, m3, m4, m5 = st.columns(5)
        geo = result["geometry"]
        dims = geo.get("dimensions", {}) or {}

        with m1:
            human_count = result["detections"].get("human_count", 0)
            st.metric(
                "🧍 Humans Detected",
                human_count,
                delta="CONFIRMED" if human_count > 0 else None
            )
        with m2:
            st.metric(
                "📐 Geometry",
                "✓" if geo.get("success") else "✗"
            )
        with m3:
            st.metric(
                "📏 Length",
                f"{dims.get('length_m','?')}m"
            )
        with m4:
            conf = refined.get("best_confidence", 0)
            st.metric(
                "✅ Confidence",
                f"{conf*100:.0f}%"
            )
        with m5:
            pred = result["expert_prediction"]
            st.metric(
                "🎯 Detected",
                pred.get(
                    "predicted_class", "unknown"
                ).upper()
            )

        st.divider()

        # Main content columns
        map_col, info_col, explain_col = st.columns([2,2,2])
        with map_col:
            tab_3d, tab_heat = st.tabs(["🗺️ 3D Room Map", "🔥 Detection Heatmap"])

            with tab_3d:
                st.plotly_chart(
                    result["figure"],
                    use_container_width=True
                )

            with tab_heat:
                from src.visualization.heatmap_renderer import HeatmapRenderer
                hr = HeatmapRenderer()
                heatmap_data = result["detections"].get("heatmap_data", [])
                geo = result["geometry"]
                dims = geo.get("dimensions", {}) or {}
                room_dims = [
                    dims.get("length_m", 10),
                    dims.get("width_m", 8)
                ]
                if heatmap_data:
                    human_count = result["detections"].get("human_count", 0)
                    st.markdown(f"**{human_count} person(s) detected**")
                    hfig = hr.build_heatmap(
                        heatmap_data,
                        room_dims=room_dims,
                        title=f"Detection Heatmap — {human_count} Person(s)"
                    )
                else:
                    hfig = hr.get_empty_heatmap(
                        "No humans detected in this signal"
                    )
                st.plotly_chart(hfig, use_container_width=True)

            # Proof summary
            st.markdown(f"""
            <div class='rescue-card'>
                <p style='color:#00d4ff; margin:0 0 8px 0;
                font-size:12px;'>
                    📋 PROOF SUMMARY
                </p>
                <p style='color:#ccc; margin:0; font-size:12px;'>
                    {result.get('proof_summary', 'N/A')}
                </p>
            </div>
            """, unsafe_allow_html=True)

        with info_col:
            st.markdown("### 🔍 Detection Log")

            # Detections
            detections = scored.get("detections", [])
            for i, det in enumerate(detections):
                card = (
                    "alert-critical"
                    if det.get("alert_level") == "CRITICAL"
                    else "alert-warning"
                    if det.get("alert_level") == "WARNING"
                    else "rescue-card"
                )
                st.markdown(f"""
                <div class='{card}'>
                    <b>Detection #{i+1}</b><br>
                    {det.get('display_message', '')}
                    <br><br>
                    <small style='color:#888;'>
                        {det.get('proof', '')}
                    </small>
                </div>
                """, unsafe_allow_html=True)

            # Active findings
            findings = refined.get("findings", [])
            if findings:
                st.markdown("**🔬 Active Findings:**")
                for f in findings:
                    color = (
                        "#ff4444"
                        if f.get("type") == "human_presence"
                        else "#ff8800"
                        if f.get("type") == "possible_human"
                        else "#888"
                    )
                    st.markdown(f"""
                    <div class='rescue-card'>
                        <p style='color:{color}; margin:0;
                        font-size:12px;'>
                            {f.get('summary','')}
                        </p>
                        <p style='color:#888; margin:4px 0 0 0;
                        font-size:11px;'>
                            Confidence: 
                            {f.get('confidence',0)*100:.0f}%
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    # Add this after the existing 5 metric cards
                    with st.container():
                        mat_col1, mat_col2 = st.columns(2)

                        with mat_col1:
                            mat = result.get("material_detection", {})
                            st.markdown(f"""
                            <div class='rescue-card'>
                                <p style='color:#00d4ff; margin:0 0 4px 0; font-size:11px;'>
                                    WALL MATERIAL
                                </p>
                                <p style='color:#fff; margin:0; font-size:16px; font-weight:bold;'>
                                    {mat.get('icon', '❓')} {mat.get('label', 'Unknown')}
                                </p>
                                <p style='color:#888; margin:0; font-size:10px;'>
                                    {mat.get('confidence', 0)*100:.0f}% confidence
                                </p>
                            </div>
                            """, unsafe_allow_html=True)

                        with mat_col2:
                            bg = result.get("background_characterization", {})
                            sources = bg.get("detected_sources", [])
                            source_text = sources[0]["source"] if sources else "None detected"
                            st.markdown(f"""
                            <div class='rescue-card'>
                                <p style='color:#00d4ff; margin:0 0 4px 0; font-size:11px;'>
                                    BACKGROUND NOISE
                                </p>
                                <p style='color:#fff; margin:0; font-size:16px; font-weight:bold;'>
                                    {source_text[:30]}
                                </p>
                                <p style='color:#888; margin:0; font-size:10px;'>
                                    {len(bg.get('exclusion_zones', []))} freq zones excluded
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
                    st.markdown(f"""
                    <div class='rescue-card'>
                        <p style='color:#00d4ff; margin:0 0 4px 0; font-size:11px;'>NOISE REDUCTION</p>
                        <p style='color:#fff; margin:0; font-size:18px; font-weight:bold;'>
                            {result.get('noise_reduction_db', 0):.1f}dB
                        </p>
                        <p style='color:#888; margin:0; font-size:10px;'>
                            {result['noise_profile']['message'] if result['noise_profile']['has_profile'] else 'No profile'}
                        </p>
                        </div>
                        """, unsafe_allow_html=True)
        with explain_col:
            st.markdown("### 📋 Situation Report")
            from src.pipeline.explainer import ExplainerModel
            explainer = ExplainerModel()
            with st.spinner("Generating report..."):
                explanation = explainer.explain(result)
            source_badge = "🤖 AI" if explanation["source"] == "claude_api" else "📝 Auto"
            st.markdown(f"""
            <div style='
                background: linear-gradient(135deg, #0a1628, #0d1f35);
                border: 1px solid #00d4ff;
                border-radius: 8px;
                padding: 16px;
                margin-bottom: 12px;
            '>
                <p style='color:#00d4ff; margin:0 0 8px 0; font-size:11px;'>
                    {source_badge} SITUATION REPORT
                </p>
                <p style='color:#ffffff; margin:0; font-size:13px; line-height:1.6;'>
                    {explanation["explanation"]}
                </p>
            </div>
            """, unsafe_allow_html=True)
            ctx = explanation["context"]
            st.markdown(f"""
            <div style='
                background:#0a0f1e;
                border:1px solid #1a2a3a;
                border-radius:8px;
                padding:12px;
            '>
                <p style='color:#00d4ff; margin:0 0 8px 0; font-size:11px;'>KEY FACTS</p>
                <p style='color:#ccc; margin:0; font-size:12px; line-height:1.8;'>
                    👤 Humans: <b style="color:white">{ctx["human_count"]}</b><br>
                    🏠 Environment: <b style="color:white">{ctx["env_label"]}</b><br>
                    🧱 Material: <b style="color:white">{ctx["material_label"]}</b><br>
                    📐 Room: <b style="color:white">{"{}m × {}m × {}m".format(ctx["room_length"], ctx["room_width"], ctx["room_height"]) if ctx["geo_success"] and ctx["room_length"] else "Unknown"}</b><br>
                    🔊 Noise: <b style="color:white">{", ".join(ctx["bg_sources"][:2]) if ctx["bg_sources"] else "None detected"}</b>
                </p>
            </div>
            """, unsafe_allow_html=True)
        # Analysis passes detail
        if show_passes:
            st.divider()
            st.markdown("### 🔬 Analysis Pass Detail")
            pass_results = refined.get("pass_results", [])
            cols = st.columns(len(pass_results)) \
                if pass_results else []

            for i, (col, pass_r) in enumerate(
                zip(cols, pass_results)
            ):
                with col:
                    conf = pass_r.get(
                        "overall_confidence", 0
                    )
                    st.markdown(f"""
                    <div class='rescue-card'>
                        <p style='color:#00d4ff; margin:0;
                        font-size:12px;'>
                            PASS {i+1}
                        </p>
                        <p style='margin:4px 0; font-size:12px;'>
                            {pass_r.get(
                                'pass_description',''
                            )}
                        </p>
                        <p style='color:#888; margin:0;
                        font-size:11px;'>
                            Confidence: {conf*100:.0f}%<br>
                            Bands: {len(pass_r.get(
                                'active_bands', []
                            ))}<br>
                            Time: {pass_r.get(
                                'processing_time_ms', 0
                            )}ms
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

        # Stage timing
        if show_timing:
            st.divider()
            st.markdown("### ⏱️ Stage Timing")
            times = result.get("stage_times", {})
            t_cols = st.columns(len(times))
            for col, (stage, ms) in zip(
                t_cols, times.items()
            ):
                with col:
                    st.metric(stage.replace("_", " ").title(),
                              f"{ms}ms")

        # Raw data
        with st.expander("📡 Raw Pipeline Data"):
            tab1, tab2, tab3 = st.tabs([
                "Environment", "Geometry", "Prediction"
            ])
            with tab1:
                st.json({
                    "environment": env["environment"],
                    "label": env["label"],
                    "confidence": env["confidence"],
                    "measurements": env.get("measurements")
                })
            with tab2:
                st.json({
                    "success": geo.get("success"),
                    "dimensions": geo.get("dimensions"),
                    "material": geo.get("material", {}).get(
                        "label"
                    ),
                    "confidence": geo.get("confidence")
                })
            with tab3:
                st.json(result["expert_prediction"])

    except Exception as e:
        progress.empty()
        stage_display.empty()
        st.error(f"Pipeline error: {str(e)}")
        st.exception(e)

# ============================================
# FOOTER
# ============================================
st.divider()
st.markdown("""
<div style='text-align:center; color:#444;
font-size:11px; padding:10px 0;'>
    AcousticRescue v2.0 — Adaptive Acoustic Intelligence<br>
    Deterministic | Explainable | Emergency-Grade
</div>
""", unsafe_allow_html=True)