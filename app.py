import streamlit as st
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import Draw
import plotly.express as px
import plotly.graph_objects as go
import os
from streamlit_ketcher import st_ketcher
from dotenv import load_dotenv
import base64

load_dotenv()

# Page Config
st.set_page_config(
    page_title="Raccoon Chem | Safe or Toxic?", layout="wide", page_icon="🦝"
)


def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


local_css("assets/style.css")

BACKEND_URL = "http://localhost:8000"

# title header
col_head1, col_head2 = st.columns([1, 5])
with col_head1:
    if os.path.exists("assets/racoon_icon.png"):
        st.image("assets/racoon_icon.png", width=200)
    else:
        st.markdown("# Raccoon")  # Fallback
with col_head2:
    st.title("Raccoon Chemistry Validator")
    st.markdown("### Is your molecule safe? Ask the Raccoon!")


# constants & state
if "analyzed" not in st.session_state:
    st.session_state["analyzed"] = False
if "analyzed_smiles" not in st.session_state:
    st.session_state["analyzed_smiles"] = ""

# sidebar
with st.sidebar:
    st.header("Settings")
    input_type = st.radio("Input Mode", ["Draw", "Text (SMILES)"])

    st.divider()
    with st.expander("API Keys (Optional)"):
        default_key = os.getenv("GEMINI_API_KEY", "")
        gemini_key = st.text_input("Gemini API Key", value=default_key, type="password")

    st.info(
        "The Raccoon helps you predict cardiotoxicity and check physicochemical properties."
    )

# Input section
input_container = st.container()

with input_container:
    current_input_smiles = ""

    if input_type == "Draw":
        st.subheader("Draw your molecule")
        ketcher_smiles = st_ketcher(
            value=st.session_state.get("last_smiles", ""), height=450
        )

        col_btn, _ = st.columns([1, 4])
        with col_btn:
            if st.button("Analyze Structure", use_container_width=True):
                st.session_state["analyzed"] = True
                st.session_state["analyzed_smiles"] = ketcher_smiles
                st.session_state["last_smiles"] = ketcher_smiles

    else:
        st.subheader("Paste SMILES string")
        text_val = st.text_area(
            "SMILES",
            value="",
            placeholder="Enter SMILES string here (e.g. C1=CC=CC=C1)",
            height=150,
        )
        col_btn, _ = st.columns([1, 4])
        with col_btn:
            if st.button("Analyze Text", use_container_width=True):
                if not text_val:
                    st.warning("Please enter a SMILES string first!")
                else:
                    st.session_state["analyzed"] = True
                    st.session_state["analyzed_smiles"] = text_val


if st.session_state["analyzed"] and st.session_state["analyzed_smiles"]:
    st.markdown("---")
    current_smiles = st.session_state["analyzed_smiles"]

    try:
        val_resp = requests.post(
            f"{BACKEND_URL}/validate_smiles",
            json={"smiles": current_smiles, "api_key": gemini_key or ""},
        )
        val_data = val_resp.json()

        if not val_data["valid"]:
            st.error("Oh no! The molecule is broken.")
            col_err1, col_err2 = st.columns([1, 1])
            with col_err1:
                if val_data["image"]:
                    import base64

                    st.image(
                        base64.b64decode(val_data["image"]),
                        caption="Structural Error Detected",
                        use_container_width=True,
                    )
            with col_err2:
                st.warning(f"**Issue:** {val_data['explanation']}")
                st.markdown("Try fixing the red highlighted atoms in the editor!")
            st.stop()

    except Exception as e:
        st.error(f"Connection Error: {e}")
        st.stop()

    try:

        pred_resp = requests.post(
            f"{BACKEND_URL}/predict", json={"smiles": current_smiles}
        )
        if pred_resp.status_code != 200:
            st.error(
                f"Prediction Service Unavailable: {pred_resp.json().get('detail', 'Backend Error')}"
            )
            st.stop()

        pred_data = pred_resp.json()

        prop_resp = requests.post(
            f"{BACKEND_URL}/properties", json={"smiles": current_smiles}
        )
        prop_data = prop_resp.json()

        viz_resp = requests.post(
            f"{BACKEND_URL}/visualize", json={"smiles": current_smiles}
        )
        viz_data = viz_resp.json() if viz_resp.status_code == 200 else {}

    except Exception as e:
        st.error(f"Could not connect to backend. Is it running? Error: {e}")
        st.stop()

    is_toxic = pred_data.get("is_toxic", False)
    prob = pred_data.get("toxicity_probability", 0.0)

    st.markdown("## Analysis Results")

    col_hero_1, col_hero_2, col_hero_3 = st.columns([2, 2, 3])

    with col_hero_1:
        st.markdown("### Structure")
        mol = Chem.MolFromSmiles(current_smiles)
        if mol:
            img = Draw.MolToImage(mol, size=(400, 400))
            st.image(img, use_container_width=True)

    with col_hero_2:
        st.markdown("### Verdict")
        if is_toxic:
            st.markdown('<div class="toxic-badge">TOXIC!</div>', unsafe_allow_html=True)
            if os.path.exists("assets/toxic.PNG"):
                st.image(
                    "assets/toxic.PNG",
                    caption="Raccoon is scared!",
                    use_container_width=True,
                )
            st.markdown(f"**Confidence:** {prob*100:.1f}%")
        else:
            st.markdown('<div class="safe-badge">SAFE!</div>', unsafe_allow_html=True)
            if os.path.exists("assets/safe.PNG"):
                st.image(
                    "assets/safe.PNG",
                    caption="Raccoon is happy!",
                    use_container_width=True,
                )
            st.markdown(f"**Confidence:** {(1-prob)*100:.1f}%")

    with col_hero_3:
        st.markdown("### Properties")
        c1, c2 = st.columns(2)
        c1.metric("Weight (MW)", f"{prop_data['MW']:.1f}")
        c2.metric("LogP", f"{prop_data['LogP']:.1f}")
        c1.metric("H-Donors", prop_data["HBD"])
        c2.metric("H-Acceptors", prop_data["HBA"])

        st.markdown("#### Lipinski Rules")
        if prop_data["Lipinski_Violations"] > 0:
            st.warning(f"Violations: {prop_data['Lipinski_Violations']}")
            for v in prop_data["Violations_Details"]:
                st.caption(f"• {v}")
        else:
            st.success("All Rules Passed!")

    st.markdown("---")
    tab1, tab2 = st.tabs(["3D Landscape", "Why is it Toxic?"])

    with tab1:
        st.markdown("### Chemical Space Navigation (3D)")
        st.caption("Click on any dot to see its structure.")

        if os.path.exists("data/clean_data.csv"):
            df = pd.read_csv("data/clean_data.csv")

            user_x = viz_data.get("x", 0.0)
            user_y = viz_data.get("y", 0.0)
            user_z = viz_data.get("z", 0.0)

            df["dist"] = (
                (df["tsne_x"] - user_x) ** 2
                + (df["tsne_y"] - user_y) ** 2
                + (df["tsne_z"] - user_z) ** 2
            ) ** 0.5

            subset = df.nsmallest(100, "dist").copy()

            def get_mol_img_html(smiles):
                try:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol:
                        d2d = Draw.MolDraw2DCairo(150, 150)
                        d2d.drawOptions().clearBackground = False
                        d2d.DrawMolecule(mol)
                        d2d.FinishDrawing()
                        b64 = base64.b64encode(d2d.GetDrawingText()).decode()
                        return f'<img src="data:image/png;base64,{b64}">'
                except:
                    return ""
                return ""

            subset["img_html"] = subset["smiles"].apply(get_mol_img_html)

            fig_3d = go.Figure()

            fig_3d.add_trace(
                go.Scatter3d(
                    x=df["tsne_x"],
                    y=df["tsne_y"],
                    z=df["tsne_z"],
                    mode="markers",
                    marker=dict(
                        size=3,
                        color=df["ACTIVITY"],
                        colorscale=["#00cc66", "#ff4b4b"],
                        opacity=0.2,
                        colorbar=dict(title="Toxicity"),
                    ),
                    text=df["ACTIVITY"].map({0: "Safe", 1: "Toxic"}),
                    hovertemplate="<b>Class:</b> %{text}<br><b>SMILES:</b> %{customdata}<extra></extra>",
                    customdata=df["smiles"],
                    name="Chemical Space",
                )
            )

            fig_3d.add_trace(
                go.Scatter3d(
                    x=subset["tsne_x"],
                    y=subset["tsne_y"],
                    z=subset["tsne_z"],
                    mode="markers",
                    marker=dict(
                        size=8,
                        color="#f1c40f",
                        line=dict(
                            width=3,
                            color=subset["ACTIVITY"].map({0: "#00cc66", 1: "#ff4b4b"}),
                        ),
                    ),
                    text=subset["smiles"],
                    customdata=subset["ACTIVITY"].map({0: "Safe", 1: "Toxic"}),
                    hovertemplate="<b>SMILES:</b> %{text}<br><b>Class:</b> %{customdata}<extra></extra>",  # ADDED TO HOVER
                    name="Neighbors",
                )
            )

            fig_3d.add_trace(
                go.Scatter3d(
                    x=[user_x],
                    y=[user_y],
                    z=[user_z],
                    mode="markers",
                    marker=dict(
                        size=12,
                        color="#0000ff",
                        symbol="diamond",
                        line=dict(width=2, color="white"),
                    ),
                    name="Input Molecule",
                    hoverinfo="text",
                    text="YOUR MOLECULE",
                )
            )

            # We use session state because we need to define the image BEFORE rendering the chart,
            # but we get the click result AFTER rendering the chart.
            if "hud_smiles" not in st.session_state:
                st.session_state["hud_smiles"] = current_smiles

            hud_smiles = st.session_state["hud_smiles"]

            hud_img_str = ""
            try:
                mol_hud = Chem.MolFromSmiles(hud_smiles)
                if mol_hud:
                    d2d_hud = Draw.MolDraw2DCairo(200, 200)
                    d2d_hud.drawOptions().clearBackground = False
                    d2d_hud.DrawMolecule(mol_hud)
                    d2d_hud.FinishDrawing()
                    b64_hud = base64.b64encode(d2d_hud.GetDrawingText()).decode()
                    hud_img_str = f"data:image/png;base64,{b64_hud}"
            except:
                pass

            fig_3d.update_layout(
                scene=dict(
                    xaxis=dict(
                        title="t-SNE-1",
                        visible=True,
                        showgrid=True,
                        gridcolor="lightgrey",
                    ),
                    yaxis=dict(
                        title="t-SNE-2",
                        visible=True,
                        showgrid=True,
                        gridcolor="lightgrey",
                    ),
                    zaxis=dict(
                        title="t-SNE-3",
                        visible=True,
                        showgrid=True,
                        gridcolor="lightgrey",
                    ),
                    bgcolor="rgba(240,242,246,0.5)",
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=True,
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="left",
                    x=0.01,
                    bgcolor="rgba(255,255,255,0.5)",
                ),
                margin=dict(l=0, r=0, t=0, b=0),
                height=600,
                title="Interactive 3D Space (Click points to see structure)",
                clickmode="event+select",
            )

            selection = st.plotly_chart(
                fig_3d,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="chem_space_3d",
            )

            selected_indices = []
            if (
                selection
                and "selection" in selection
                and "points" in selection["selection"]
            ):
                for pt in selection["selection"]["points"]:
                    if pt.get("curve_number") == 0:
                        selected_indices.append(pt["point_index"])

            gallery_molecules = pd.DataFrame()

            if selected_indices:
                gallery_molecules = df.iloc[selected_indices]

                st.markdown("### Cluster Close-up")
                st.caption("Detailed view of selected molecules.")

                detail_subset = gallery_molecules.head(20)

                fig_detail = px.scatter(
                    detail_subset,
                    x="tsne_x",
                    y="tsne_y",
                    color="ACTIVITY",
                    color_continuous_scale=["#00cc66", "#ff4b4b"],
                    title=f"Micro-Cluster View ({len(detail_subset)} items)",
                    height=500,
                )

                fig_detail.update_traces(
                    marker=dict(size=12, line=dict(width=2, color="DarkSlateGrey"))
                )
                fig_detail.update_layout(
                    xaxis=dict(visible=False, showgrid=False),
                    yaxis=dict(visible=False, showgrid=False),
                    plot_bgcolor="white",
                )

                for _, row in detail_subset.iterrows():
                    mol_d = Chem.MolFromSmiles(row["smiles"])
                    if mol_d:
                        d2d = Draw.MolDraw2DCairo(150, 150)
                        d2d.drawOptions().clearBackground = False
                        d2d.DrawMolecule(mol_d)
                        d2d.FinishDrawing()
                        b64_d = base64.b64encode(d2d.GetDrawingText()).decode()

                        fig_detail.add_layout_image(
                            dict(
                                source=f"data:image/png;base64,{b64_d}",
                                x=row["tsne_x"],
                                y=row["tsne_y"],
                                xref="x",
                                yref="y",
                                sizex=1.5,
                                sizey=1.5,
                                xanchor="center",
                                yanchor="middle",
                                layer="above",
                            )
                        )

                st.plotly_chart(fig_detail, use_container_width=True)

            else:
                gallery_molecules = subset.head(8)

            if selected_indices:
                st.markdown(f"**Gallery: Selected Molecules**")
            else:
                st.markdown(f"**Gallery: Nearest Neighbors (Closest to You)**")

            if not gallery_molecules.empty:
                display_mols = gallery_molecules.head(12)

                n_cols = 4
                cols = st.columns(n_cols)
                for i, (_, row) in enumerate(display_mols.iterrows()):
                    with cols[i % n_cols]:
                        mol_n = Chem.MolFromSmiles(row["smiles"])
                        if mol_n:
                            img_n = Draw.MolToImage(mol_n, size=(200, 200))
                            activity_label = (
                                "Toxic" if row.get("ACTIVITY", 0) == 1 else "Safe"
                            )
                            border_color = (
                                "#ff4b4b" if activity_label == "Toxic" else "#00cc66"
                            )
                            st.image(
                                img_n,
                                use_container_width=True,
                            )
                            st.markdown(
                                f"<div style='text-align: center; color: {border_color}; font-weight: bold; border: 2px solid {border_color}; border-radius: 5px; padding: 2px; margin-top: -10px;'>{activity_label}</div>",
                                unsafe_allow_html=True,
                            )
                            with st.expander("SMILES"):
                                st.code(row["smiles"])

                if len(gallery_molecules) > 12:
                    st.caption(f"...and {len(gallery_molecules) - 12} more selected.")
            else:
                st.info(
                    "Tip: Use the Box Select tool on the 3D plot to inspect a cluster!"
                )

        else:
            st.warning("Training data csv not found.")

    with tab2:
        st.markdown("### Visual Toxicity Map")
        st.info(
            "The map below highlights the top 3 structural motifs driving the predicted toxicity."
        )

        if st.button("Generate Visual Map"):
            with st.spinner("Calculating and highlighting critical substructures..."):
                try:
                    bit_resp = requests.post(
                        f"{BACKEND_URL}/visualize_bits", json={"smiles": current_smiles}
                    )
                    bit_data = bit_resp.json()
                    st.session_state["bit_explanation_img"] = bit_data.get("image")
                    if bit_data.get("message"):
                        st.info(bit_data["message"])
                except Exception as e:
                    st.error(f"Fragment Analysis Error: {e}")

        if "bit_explanation_img" in st.session_state and st.session_state.get(
            "bit_explanation_img"
        ):
            import base64

            st.image(
                base64.b64decode(st.session_state["bit_explanation_img"]),
                caption="Top 3 Toxic Motifs (SHAP)",
                use_container_width=False,
                width=700,
            )

        st.divider()
        st.markdown("### Ask the Expert Model (LLM)")
        if not gemini_key:
            st.info("Please enter a Gemini API Key in the sidebar to use this feature.")
        else:
            if st.button("Generate Text Explanation"):
                with st.spinner("Thinking..."):
                    try:
                        ai_resp = requests.post(
                            f"{BACKEND_URL}/explain_toxicity_gemini",
                            json={"smiles": current_smiles, "api_key": gemini_key},
                        )
                        ai_data = ai_resp.json()
                        st.markdown(ai_data["explanation"])
                    except Exception as e:
                        st.error(f"AI Error: {e}")
