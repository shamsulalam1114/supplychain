import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# Enterprise Page Configuration & Global Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="HospitAI Procurement Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Clean Corporate CSS (Zero Emojis, High-Contrast Professional Hierarchy)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0f172a;
    }
    
    .top-navbar {
        background-color: #0f172a;
        padding: 18px 28px;
        border-radius: 8px;
        color: #ffffff;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 22px;
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .brand-subtitle {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-top: 3px;
        margin-bottom: 0;
    }
    
    .kpi-container {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 18px 20px;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    .kpi-title {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #64748b;
        letter-spacing: 0.06em;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f172a;
        margin: 4px 0;
    }
    .kpi-footnote {
        font-size: 0.78rem;
        color: #059669;
        font-weight: 500;
    }
    
    .surface-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 22px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
        margin-bottom: 20px;
    }
    
    .status-pill {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .status-increased {
        background-color: #ecfdf5;
        color: #065f46;
        border: 1px solid #a7f3d0;
    }
    .status-same {
        background-color: #eff6ff;
        color: #1e40af;
        border: 1px solid #bfdbfe;
    }
    .status-decreased {
        background-color: #fffbeb;
        color: #92400e;
        border: 1px solid #fde68a;
    }
    .status-discontinued {
        background-color: #fef2f2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }
    
    .recommendation-panel {
        background: #f8fafc;
        border-left: 3px solid #0284c7;
        padding: 14px 18px;
        border-radius: 0 6px 6px 0;
        margin-top: 14px;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #1e293b;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        padding: 0 20px;
        font-size: 0.92rem;
        font-weight: 600;
        color: #64748b;
        border-radius: 6px 6px 0 0;
    }
    .stTabs [aria-selected="true"] {
        color: #0284c7 !important;
        border-bottom: 2px solid #0284c7 !important;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Resource Loading & Initialization
# -----------------------------------------------------------------------------
@st.cache_resource
def load_system_artifacts():
    with open("best_centralized_model.pkl", "rb") as f:
        cent_model = pickle.load(f)
    with open("best_global_stacking_model.pkl", "rb") as f:
        fed_model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("feature_cols.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    return cent_model, fed_model, scaler, feature_cols

@st.cache_data
def load_historical_data():
    if os.path.exists("hospitality_supplier_selection_data.csv"):
        return pd.read_csv("hospitality_supplier_selection_data.csv")
    return None

try:
    centralized_model, federated_model, scaler, all_feature_cols = load_system_artifacts()
    df_raw = load_historical_data()
except Exception as e:
    st.error(f"Failed to load core machine learning models: {e}")
    st.stop()

top_features = ['months_as_supplier', 'lead_time_days', 'previous_complaints', 'C1', 'C3', 'C2', 'C6', 'C5', 'C12', 'C8', 'C7', 'C2_x_C3', 'operational_risk_index', 'supplier_tier_encoded']
target_classes = ['Discontinued', 'Decreased', 'Remained same', 'Increased']

criteria_definitions = {
    'C1': ('Food Safety & Hygiene', 'Hygiene certifications, temperature control systems, HACCP/ISO compliance'),
    'C2': ('Product Quality & Freshness', 'Batch consistency, freshness grade, defect rates, shelf-life integrity'),
    'C3': ('Delivery Punctuality', 'Schedule adherence during peak breakfast/banquet receiving windows'),
    'C4': ('Order Volume Elasticity', 'Capacity to absorb short-notice surge orders and emergency additions'),
    'C5': ('Financial Health & Solvency', 'Audited creditworthiness, solvency history, uninterrupted trading continuity'),
    'C6': ('Price Competitiveness', 'Unit rate benchmark against spot market, volume rebate structures'),
    'C7': ('Payment Term Flexibility', 'Trade credit grace periods (30, 60, or 90 calendar days)'),
    'C8': ('Traceability & Cold-Chain IoT', 'Electronic batch logging, GPS cold-chain tracking, digital invoicing'),
    'C9': ('Geographic Proximity', 'Distribution center transit radius to hotel premises'),
    'C10': ('Account Responsiveness', 'Key account manager availability, speed of issue escalation'),
    'C11': ('Customization & Green Packaging', 'Eco-friendly biodegradable packaging, custom cut specifications'),
    'C12': ('Business Continuity Resilience', 'Disruption mitigation (floods, transportation strikes, supply outages)')
}

# -----------------------------------------------------------------------------
# Top Header Banner with Engine Selector
# -----------------------------------------------------------------------------
header_col1, header_col2 = st.columns([2.5, 1.2])

with header_col1:
    st.markdown("""
    <div style="margin-bottom: 12px;">
        <span style="font-size: 1.5rem; font-weight: 700; color: #0f172a; letter-spacing: -0.02em;">HOSPITAI PROCUREMENT INTELLIGENCE</span>
        <div style="font-size: 0.85rem; color: #64748b; margin-top: 2px;">Enterprise Decision Support System for Hotel Supply Chain Governance in Bangladesh</div>
    </div>
    """, unsafe_allow_html=True)

with header_col2:
    selected_engine = st.selectbox(
        "Active Decision Engine:",
        ["Centralized Intelligence (Random Forest)", "Federated Intelligence (FedAvg Stacking)"],
        index=0,
        help="Centralized utilizes the global cross-validation benchmark. Federated utilizes on-premise privacy-preserving FedAvg parameters across 5 hotel silos without sharing commercial ledgers."
    )

active_model = centralized_model if "Centralized" in selected_engine else federated_model

# -----------------------------------------------------------------------------
# Top-Level Horizontal Multi-Tab Navigation
# -----------------------------------------------------------------------------
tab_overview, tab_single, tab_compare, tab_batch, tab_directory, tab_policy = st.tabs([
    "Executive Dashboard",
    "Supplier Assessment",
    "Comparative Benchmarking",
    "Batch Portfolio Scoring",
    "Supplier Directory",
    "Strategic Governance Policy"
])

# -----------------------------------------------------------------------------
# TAB 1: EXECUTIVE DASHBOARD
# -----------------------------------------------------------------------------
with tab_overview:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    
    # KPI Row
    col_k1, col_k2, col_k3, col_k4 = st.columns(4)
    with col_k1:
        st.markdown("""
        <div class="kpi-container">
            <div class="kpi-title">Audited Suppliers</div>
            <div class="kpi-value">442</div>
            <div class="kpi-footnote">Across 32 Hotel Properties</div>
        </div>
        """, unsafe_allow_html=True)
    with col_k2:
        st.markdown("""
        <div class="kpi-container">
            <div class="kpi-title">Active Contract Base</div>
            <div class="kpi-value">364</div>
            <div class="kpi-footnote">82.4% Retention & Growth</div>
        </div>
        """, unsafe_allow_html=True)
    with col_k3:
        st.markdown("""
        <div class="kpi-container">
            <div class="kpi-title">Strategic Tier-1 Partners</div>
            <div class="kpi-value">39</div>
            <div class="kpi-footnote">Multi-Year Allocation</div>
        </div>
        """, unsafe_allow_html=True)
    with col_k4:
        st.markdown("""
        <div class="kpi-container">
            <div class="kpi-title">Flagged for Offboarding</div>
            <div class="kpi-value">78</div>
            <div class="kpi-footnote" style="color: #dc2626;">Under Restriction / Exit</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    col_chart_left, col_chart_right = st.columns([1, 1.3])
    
    with col_chart_left:
        st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
        st.markdown("<strong>Contract Allocation Profile</strong>", unsafe_allow_html=True)
        
        status_counts = df_raw['Business trend'].value_counts().reset_index()
        status_counts.columns = ['Status', 'Count']
        
        palette_map = {
            'Increased': '#059669',
            'Remained same': '#0284c7',
            'Decreased': '#d97706',
            'Discontinued': '#dc2626'
        }
        
        fig_donut = px.pie(
            status_counts, values='Count', names='Status',
            hole=0.6,
            color='Status',
            color_discrete_map=palette_map
        )
        fig_donut.update_traces(textposition='inside', textinfo='percent+label', marker=dict(line=dict(color='#ffffff', width=2)))
        fig_donut.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=300)
        st.plotly_chart(fig_donut, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_chart_right:
        st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
        st.markdown("<strong>Regional Procurement Distribution</strong>", unsafe_allow_html=True)
        
        reg_breakdown = df_raw.groupby(['region', 'Business trend']).size().reset_index(name='Count')
        fig_reg = px.bar(
            reg_breakdown, x='region', y='Count', color='Business trend',
            color_discrete_map=palette_map,
            barmode='stack',
            labels={'region': 'Hotel Hub', 'Count': 'Suppliers'}
        )
        fig_reg.update_layout(
            margin=dict(t=10, b=10, l=10, r=10),
            height=300,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title="")
        )
        st.plotly_chart(fig_reg, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
    st.markdown("<strong>Commodity Category Compliance & Performance Summary</strong>", unsafe_allow_html=True)
    cat_summary = df_raw.groupby('Category').agg(
        Total_Vendors=('supplier_id', 'count'),
        Certified_Vendors=('compliance_status', lambda s: (s == 'Certified').sum()),
        Avg_Complaints=('previous_complaints', 'mean'),
        Avg_Lead_Time_Days=('lead_time_days', 'mean'),
        Avg_Tenure_Months=('months_as_supplier', 'mean')
    ).reset_index()
    cat_summary['Certification_Rate'] = (cat_summary['Certified_Vendors'] / cat_summary['Total_Vendors'] * 100).round(1).astype(str) + '%'
    cat_summary['Avg_Complaints'] = cat_summary['Avg_Complaints'].round(1)
    cat_summary['Avg_Lead_Time_Days'] = cat_summary['Avg_Lead_Time_Days'].round(1)
    cat_summary['Avg_Tenure_Months'] = cat_summary['Avg_Tenure_Months'].round(1)
    st.dataframe(cat_summary[['Category', 'Total_Vendors', 'Certification_Rate', 'Avg_Complaints', 'Avg_Lead_Time_Days', 'Avg_Tenure_Months']], use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------------------
# TAB 2: SINGLE SUPPLIER ASSESSMENT
# -------------------------------------------------------------
with tab_single:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    
    with st.expander("Preset Supplier Profiles (Fast Benchmark)", expanded=False):
        chosen_preset = st.selectbox(
            "Load Sample Baseline Profile:",
            ["Custom Parameters", "Grade A: Prime Strategic Supplier", "Grade B: Standard Operational Supplier", "Grade C: High Risk Non-Compliant Supplier"]
        )

    profile_vals = {
        'months': 24, 'lead_time': 3.0, 'complaints': 1, 'compliance': 'Certified', 'contract': 'Annual',
        'tier': 'Tier 1', 'C1': 6.2, 'C2': 6.0, 'C3': 5.8, 'C4': 5.0, 'C5': 5.4, 'C6': 5.8,
        'C7': 5.2, 'C8': 5.4, 'C9': 5.0, 'C10': 5.2, 'C11': 4.8, 'C12': 5.2
    }

    if chosen_preset == "Grade A: Prime Strategic Supplier":
        profile_vals.update({'months': 48, 'lead_time': 1.5, 'complaints': 0, 'compliance': 'Certified', 'tier': 'Tier 1',
                             'C1': 6.8, 'C2': 6.9, 'C3': 6.7, 'C5': 6.4, 'C6': 6.6, 'C8': 6.4, 'C12': 6.5})
    elif chosen_preset == "Grade C: High Risk Non-Compliant Supplier":
        profile_vals.update({'months': 8, 'lead_time': 8.5, 'complaints': 5, 'compliance': 'Uncertified', 'tier': 'Tier 3',
                             'C1': 2.7, 'C2': 2.9, 'C3': 3.0, 'C5': 2.4, 'C6': 3.2, 'C8': 2.0, 'C12': 2.2})
    elif chosen_preset == "Grade B: Standard Operational Supplier":
        profile_vals.update({'months': 18, 'lead_time': 4.5, 'complaints': 2, 'compliance': 'Pending', 'tier': 'Tier 2',
                             'C1': 4.8, 'C2': 4.7, 'C3': 4.5, 'C5': 4.6, 'C6': 4.6, 'C8': 4.2, 'C12': 4.4})

    st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
    st.markdown("<strong>Section 1: Commercial & Operational Baseline</strong>", unsafe_allow_html=True)
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    with col_p1:
        vendor_name_input = st.text_input("Supplier / Entity Name", value="Apex Agro & Food Service Ltd.")
        vendor_tier_input = st.selectbox("Supplier Hierarchy", ["Tier 1", "Tier 2", "Tier 3"], index=["Tier 1", "Tier 2", "Tier 3"].index(profile_vals['tier']))
    with col_p2:
        vendor_tenure_input = st.number_input("Tenure (Months as Approved Supplier)", 1, 120, int(profile_vals['months']))
        vendor_contract_input = st.selectbox("Agreement Structure", ["Annual", "Multi-Year", "Spot-Order"], index=["Annual", "Multi-Year", "Spot-Order"].index(profile_vals['contract']))
    with col_p3:
        vendor_lead_input = st.number_input("Mean Lead Time (Days)", 0.5, 30.0, float(profile_vals['lead_time']), 0.5)
        vendor_complaints_input = st.number_input("Recorded Service Non-Conformances", 0, 20, int(profile_vals['complaints']))
    with col_p4:
        vendor_compliance_input = st.selectbox("Hygiene Certification Status", ["Certified", "Pending", "Uncertified"], index=["Certified", "Pending", "Uncertified"].index(profile_vals['compliance']))
        st.caption(f"Active Scoring Protocol: **{selected_engine}**")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
    st.markdown("<strong>Section 2: Audited Criteria Ratings (1.0 = Unacceptable | 7.0 = Superior)</strong>", unsafe_allow_html=True)
    
    crit_col_a, crit_col_b, crit_col_c = st.columns(3)
    
    single_scores = {}
    with crit_col_a:
        st.markdown("<span style='font-size: 0.85rem; font-weight: 700; color: #1e40af;'>QUALITY, SAFETY & RESILIENCE</span>", unsafe_allow_html=True)
        for c_id in ['C1', 'C2', 'C12']:
            single_scores[c_id] = st.slider(f"{c_id}: {criteria_definitions[c_id][0]}", 1.0, 7.0, float(profile_vals[c_id]), 0.1, help=criteria_definitions[c_id][1])

    with crit_col_b:
        st.markdown("<span style='font-size: 0.85rem; font-weight: 700; color: #065f46;'>LOGISTICS & FULFILLMENT</span>", unsafe_allow_html=True)
        for c_id in ['C3', 'C4', 'C8', 'C9']:
            single_scores[c_id] = st.slider(f"{c_id}: {criteria_definitions[c_id][0]}", 1.0, 7.0, float(profile_vals[c_id]), 0.1, help=criteria_definitions[c_id][1])

    with crit_col_c:
        st.markdown("<span style='font-size: 0.85rem; font-weight: 700; color: #92400e;'>COMMERCIAL & TERMS</span>", unsafe_allow_html=True)
        for c_id in ['C5', 'C6', 'C7', 'C10', 'C11']:
            single_scores[c_id] = st.slider(f"{c_id}: {criteria_definitions[c_id][0]}", 1.0, 7.0, float(profile_vals[c_id]), 0.1, help=criteria_definitions[c_id][1])
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Evaluate Supplier & Generate Committee Brief", type="primary", use_container_width=True):
        # Feature Engineering Helper
        def encode_lead(d):
            return 'Express_Local' if d <= 3.0 else ('Standard_Regional' if d <= 7.0 else 'Extended_National')
        def encode_tenure(m):
            return 'Onboarding' if m < 12 else ('Established' if m <= 36 else 'Strategic_Partner')

        c2_c3_mult = single_scores['C2'] * single_scores['C3']
        uncert_penalty = 1.5 if vendor_compliance_input == 'Uncertified' else 0.0
        risk_index = round(vendor_complaints_input * 0.8 + uncert_penalty, 2)
        tier_encoded = {'Tier 1': 0, 'Tier 2': 1, 'Tier 3': 2}[vendor_tier_input]

        row_dict = {col: 0.0 for col in all_feature_cols}
        row_dict['months_as_supplier'] = float(vendor_tenure_input)
        row_dict['lead_time_days'] = float(vendor_lead_input)
        row_dict['min_order_qty'] = 50.0
        row_dict['previous_complaints'] = float(vendor_complaints_input)
        for k in single_scores.keys():
            row_dict[k] = float(single_scores[k])
        row_dict['C2_x_C3'] = float(c2_c3_mult)
        row_dict['operational_risk_index'] = float(risk_index)
        row_dict['supplier_tier_encoded'] = float(tier_encoded)

        for flag_name in [f'contract_type_{vendor_contract_input}', f'compliance_status_{vendor_compliance_input}',
                          f'lead_time_category_{encode_lead(vendor_lead_input)}', f'tenure_category_{encode_tenure(vendor_tenure_input)}']:
            if flag_name in row_dict:
                row_dict[flag_name] = 1.0

        model_df = pd.DataFrame([row_dict])[all_feature_cols]
        scaled_input = pd.DataFrame(scaler.transform(model_df), columns=all_feature_cols)[top_features]

        pred_idx = active_model.predict(scaled_input)[0]
        pred_probabilities = active_model.predict_proba(scaled_input)[0]
        predicted_action = target_classes[pred_idx]

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown(f"### Decision Brief: **{vendor_name_input}**")
        
        eval_l, eval_r = st.columns([1.1, 1])
        
        with eval_l:
            st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
            status_css_map = {
                'Increased': 'status-increased',
                'Remained same': 'status-same',
                'Decreased': 'status-decreased',
                'Discontinued': 'status-discontinued'
            }
            action_headline_map = {
                'Increased': 'STRATEGIC PARTNER: EXPAND ALLOCATION',
                'Remained same': 'STANDARD OPERATIONAL: RENEW CONTRACT',
                'Decreased': 'AT RISK: IMPOSE RESTRICTIONS & QUOTA CUT',
                'Discontinued': 'CRITICAL RISK: TERMINATE & COMMENCE EXIT'
            }
            st.markdown(f"<span class='status-pill {status_css_map[predicted_action]}'>{action_headline_map[predicted_action]}</span>", unsafe_allow_html=True)
            st.markdown(f"<div style='margin-top: 12px; font-size: 0.9rem;'><strong>Model Confidence:</strong> <code>{pred_probabilities[pred_idx]*100:.1f}%</code> &nbsp;|&nbsp; <strong>Operational Risk Score:</strong> <code>{risk_index:.2f}</code></div>", unsafe_allow_html=True)
            
            # Policy recommendations
            if predicted_action == "Increased":
                st.markdown("""
                <div class="recommendation-panel">
                    <strong>Mandated Executive Actions:</strong><br>
                    • Authorize 15-25% increase in monthly purchase volume.<br>
                    • Offer 24-month master contract in exchange for 3% volume rebate.<br>
                    • Assign priority docking access for morning banquet logistics.
                </div>
                """, unsafe_allow_html=True)
            elif predicted_action == "Remained same":
                st.markdown("""
                <div class="recommendation-panel">
                    <strong>Mandated Executive Actions:</strong><br>
                    • Extend standard 12-month agreement on current price schedule.<br>
                    • Schedule semi-annual food safety audit.<br>
                    • Verify electronic temperature log records upon receiving.
                </div>
                """, unsafe_allow_html=True)
            elif predicted_action == "Decreased":
                st.markdown("""
                <div class="recommendation-panel" style="border-left-color: #d97706;">
                    <strong>Mandated Executive Actions:</strong><br>
                    • Enforce immediate 20% quota reduction on non-essential items.<br>
                    • Issue formal 30-day notice regarding delivery or quality defects.<br>
                    • Activate secondary supplier standby agreement.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="recommendation-panel" style="border-left-color: #dc2626;">
                    <strong>Mandated Executive Actions:</strong><br>
                    • Terminate master supply agreement immediately.<br>
                    • Revoke property entry passes and reconcile outstanding accounts.<br>
                    • Divert 100% of order quota to verified contingency partner.
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='margin-top: 14px;'><strong>Decision Probability Distribution</strong></div>", unsafe_allow_html=True)
            probs_data = pd.DataFrame({'Outcome': target_classes, 'Probability': pred_probabilities})
            fig_p = px.bar(
                probs_data, x='Probability', y='Outcome', orientation='h',
                color='Outcome',
                color_discrete_map={'Discontinued': '#dc2626', 'Decreased': '#d97706', 'Remained same': '#0284c7', 'Increased': '#059669'},
                text=probs_data['Probability'].apply(lambda v: f'{v*100:.1f}%')
            )
            fig_p.update_layout(showlegend=False, margin=dict(l=10, r=20, t=10, b=10), height=170, xaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_p, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with eval_r:
            st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
            st.markdown("<strong>Six-Dimension Strategic Radar Scorecard</strong>", unsafe_allow_html=True)
            
            radar_labels = ['Food Safety', 'Quality', 'Delivery', 'Pricing', 'Credit Terms', 'Risk Resilience']
            radar_scores = [single_scores['C1'], single_scores['C2'], single_scores['C3'], single_scores['C6'], single_scores['C7'], single_scores['C12']]
            
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatterpolar(
                r=[5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                theta=radar_labels + [radar_labels[0]],
                name='Hotel Minimum Standard (5.0)',
                line=dict(color='#cbd5e1', dash='dash'),
                fill='none'
            ))
            fig_r.add_trace(go.Scatterpolar(
                r=radar_scores + [radar_scores[0]],
                theta=radar_labels + [radar_labels[0]],
                name=vendor_name_input,
                line=dict(color='#0284c7', width=2),
                fill='toself',
                fillcolor='rgba(2, 132, 199, 0.15)'
            ))
            fig_r.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[1, 7])),
                showlegend=True,
                margin=dict(l=30, r=30, t=25, b=25),
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_r, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------------------
# TAB 3: COMPARATIVE BENCHMARKING (DUAL VENDOR A VS B)
# -------------------------------------------------------------
with tab_compare:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="surface-card">
        <strong>Dual Vendor Comparative Audit (Tender Evaluation)</strong>
        <div style="font-size: 0.85rem; color: #64748b; margin-top: 4px;">
            Directly benchmark two competing vendors competing for the same category contract to identify comparative operational advantages.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col_v1, col_v2 = st.columns(2)
    
    with col_v1:
        st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
        st.markdown("<span style='font-size: 0.95rem; font-weight: 700; color: #0f172a;'>VENDOR A PARAMETERS</span>", unsafe_allow_html=True)
        name_a = st.text_input("Entity Name (Vendor A)", value="FreshCatch Fisheries Ltd.")
        lead_a = st.number_input("Lead Time Days (A)", 0.5, 20.0, 2.5, 0.5, key="lead_a")
        complaints_a = st.number_input("Complaints Count (A)", 0, 15, 1, key="comp_a")
        comp_status_a = st.selectbox("Compliance (A)", ["Certified", "Pending", "Uncertified"], index=0, key="status_a")
        
        c1_a = st.slider("Food Safety C1 (A)", 1.0, 7.0, 6.4, 0.1, key="c1_a")
        c2_a = st.slider("Product Quality C2 (A)", 1.0, 7.0, 6.2, 0.1, key="c2_a")
        c3_a = st.slider("Delivery Reliability C3 (A)", 1.0, 7.0, 5.9, 0.1, key="c3_a")
        c6_a = st.slider("Price Terms C6 (A)", 1.0, 7.0, 5.2, 0.1, key="c6_a")
        c7_a = st.slider("Credit Days C7 (A)", 1.0, 7.0, 5.0, 0.1, key="c7_a")
        c12_a = st.slider("Risk Recovery C12 (A)", 1.0, 7.0, 5.5, 0.1, key="c12_a")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_v2:
        st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
        st.markdown("<span style='font-size: 0.95rem; font-weight: 700; color: #0f172a;'>VENDOR B PARAMETERS</span>", unsafe_allow_html=True)
        name_b = st.text_input("Entity Name (Vendor B)", value="Bay Marine Supply Corp.")
        lead_b = st.number_input("Lead Time Days (B)", 0.5, 20.0, 5.0, 0.5, key="lead_b")
        complaints_b = st.number_input("Complaints Count (B)", 0, 15, 3, key="comp_b")
        comp_status_b = st.selectbox("Compliance (B)", ["Certified", "Pending", "Uncertified"], index=1, key="status_b")
        
        c1_b = st.slider("Food Safety C1 (B)", 1.0, 7.0, 4.9, 0.1, key="c1_b")
        c2_b = st.slider("Product Quality C2 (B)", 1.0, 7.0, 5.1, 0.1, key="c2_b")
        c3_b = st.slider("Delivery Reliability C3 (B)", 1.0, 7.0, 4.6, 0.1, key="c3_b")
        c6_b = st.slider("Price Terms C6 (B)", 1.0, 7.0, 6.2, 0.1, key="c6_b")
        c7_b = st.slider("Credit Days C7 (B)", 1.0, 7.0, 5.8, 0.1, key="c7_b")
        c12_b = st.slider("Risk Recovery C12 (B)", 1.0, 7.0, 4.1, 0.1, key="c12_b")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Run Head-to-Head Comparative Evaluation", type="primary", use_container_width=True):
        def score_vendor_tuple(lead, comp, status, c1, c2, c3, c6, c7, c12):
            def l_c(d): return 'Express_Local' if d <= 3.0 else ('Standard_Regional' if d <= 7.0 else 'Extended_National')
            row = {col: 0.0 for col in all_feature_cols}
            row['months_as_supplier'] = 24.0
            row['lead_time_days'] = float(lead)
            row['min_order_qty'] = 50.0
            row['previous_complaints'] = float(comp)
            for k, val in zip(['C1', 'C2', 'C3', 'C6', 'C7', 'C12'], [c1, c2, c3, c6, c7, c12]):
                row[k] = float(val)
            for rest in ['C4', 'C5', 'C8', 'C9', 'C10', 'C11']:
                row[rest] = 5.0
            row['C2_x_C3'] = float(c2 * c3)
            row['operational_risk_index'] = float(round(comp * 0.8 + (1.5 if status == 'Uncertified' else 0.0), 2))
            row['supplier_tier_encoded'] = 1.0
            row[f'compliance_status_{status}'] = 1.0
            row[f'lead_time_category_{l_c(lead)}'] = 1.0
            df_m = pd.DataFrame([row])[all_feature_cols]
            scaled = pd.DataFrame(scaler.transform(df_m), columns=all_feature_cols)[top_features]
            p_idx = active_model.predict(scaled)[0]
            p_prob = active_model.predict_proba(scaled)[0]
            return target_classes[p_idx], p_prob[p_idx], p_prob

        dec_a, conf_a, probs_a = score_vendor_tuple(lead_a, complaints_a, comp_status_a, c1_a, c2_a, c3_a, c6_a, c7_a, c12_a)
        dec_b, conf_b, probs_b = score_vendor_tuple(lead_b, complaints_b, comp_status_b, c1_b, c2_b, c3_b, c6_b, c7_b, c12_b)

        st.markdown("### Comparative Evaluation Findings")
        comp_r1, comp_r2 = st.columns(2)
        
        with comp_r1:
            st.markdown(f"**{name_a}:** `{dec_a.upper()}` (Confidence: {conf_a*100:.1f}%)")
        with comp_r2:
            st.markdown(f"**{name_b}:** `{dec_b.upper()}` (Confidence: {conf_b*100:.1f}%)")

        st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
        radar_dims = ['Food Safety', 'Quality', 'Delivery', 'Pricing', 'Credit Terms', 'Risk Recovery']
        fig_dual = go.Figure()
        fig_dual.add_trace(go.Scatterpolar(
            r=[c1_a, c2_a, c3_a, c6_a, c7_a, c12_a, c1_a],
            theta=radar_dims + [radar_dims[0]],
            name=name_a,
            line=dict(color='#0284c7', width=2),
            fill='toself',
            fillcolor='rgba(2, 132, 199, 0.15)'
        ))
        fig_dual.add_trace(go.Scatterpolar(
            r=[c1_b, c2_b, c3_b, c6_b, c7_b, c12_b, c1_b],
            theta=radar_dims + [radar_dims[0]],
            name=name_b,
            line=dict(color='#d97706', width=2),
            fill='toself',
            fillcolor='rgba(217, 119, 6, 0.15)'
        ))
        fig_dual.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[1, 7])),
            showlegend=True,
            margin=dict(l=35, r=35, t=25, b=25),
            height=380,
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_dual, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------------------
# TAB 4: BATCH PORTFOLIO SCORING
# -------------------------------------------------------------
with tab_batch:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="surface-card">
        <strong>Batch Portfolio Audit & Scoring Engine</strong>
        <div style="font-size: 0.85rem; color: #64748b; margin-top: 4px;">
            Execute high-throughput automated classification across entire supplier ledgers for quarterly reviews or annual tender evaluation.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    batch_mode = st.radio("Batch Source:", ["Score All 442 Historical Portfolio Records", "Upload Custom Supplier CSV"], horizontal=True)
    
    if batch_mode == "Score All 442 Historical Portfolio Records":
        if st.button("Execute Portfolio Batch Audit", type="primary", use_container_width=True):
            with st.spinner("Scoring portfolio through active engine..."):
                # Prepare features
                df_b = df_raw.copy().drop(['eval_id'], axis=1)
                for col in ['C9', 'C10', 'C12', 'lead_time_days']:
                    df_b[col].fillna(df_b[col].median(), inplace=True)
                for col in ['contract_type', 'compliance_status']:
                    df_b[col].fillna(df_b[col].mode()[0], inplace=True)

                df_b['lead_time_category'] = df_b['lead_time_days'].apply(lambda d: 'Express_Local' if d <= 3.0 else ('Standard_Regional' if d <= 7.0 else 'Extended_National'))
                df_b['tenure_category'] = df_b['months_as_supplier'].apply(lambda m: 'Onboarding' if m < 12 else ('Established' if m <= 36 else 'Strategic_Partner'))
                df_b['C2_x_C3'] = df_b['C2'] * df_b['C3']
                df_b['operational_risk_index'] = (df_b['previous_complaints'] * 0.8 + (df_b['compliance_status'] == 'Uncertified').astype(int) * 1.5).round(2)
                df_b['supplier_tier_encoded'] = df_b['supplier_tier'].map({'Tier 1': 0, 'Tier 2': 1, 'Tier 3': 2}).fillna(1)

                nom_cols = ['Category', 'contract_type', 'compliance_status', 'lead_time_category', 'tenure_category']
                df_enc = pd.get_dummies(df_b, columns=nom_cols, drop_first=True)
                
                # Align columns
                for col in all_feature_cols:
                    if col not in df_enc.columns:
                        df_enc[col] = 0.0
                
                scaled_b = pd.DataFrame(scaler.transform(df_enc[all_feature_cols]), columns=all_feature_cols)[top_features]
                batch_preds = active_model.predict(scaled_b)
                batch_probs = active_model.predict_proba(scaled_b)
                
                df_results = df_raw.copy()
                df_results['AI_Recommended_Decision'] = [target_classes[i] for i in batch_preds]
                df_results['AI_Confidence'] = [round(batch_probs[i][batch_preds[i]] * 100, 1) for i in range(len(batch_preds))]
                
                st.success(f"Batch audit successfully completed for {len(df_results)} records using {selected_engine}.")
                
                b_c1, b_c2 = st.columns([1, 1.2])
                with b_c1:
                    st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
                    st.markdown("<strong>Batch Decision Breakdown</strong>", unsafe_allow_html=True)
                    b_counts = df_results['AI_Recommended_Decision'].value_counts().reset_index()
                    b_counts.columns = ['Decision', 'Count']
                    st.dataframe(b_counts, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                with b_c2:
                    st.markdown("<div class='surface-card'>", unsafe_allow_html=True)
                    st.markdown("<strong>Export Audited Portfolio</strong>", unsafe_allow_html=True)
                    csv_bytes = df_results.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Full Scored Portfolio CSV",
                        data=csv_bytes,
                        file_name='scored_supplier_portfolio_audit.csv',
                        mime='text/csv',
                        type="primary"
                    )
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                st.dataframe(df_results[['eval_id', 'hotel_name', 'Category', 'supplier_tier', 'Business trend', 'AI_Recommended_Decision', 'AI_Confidence']], use_container_width=True)
    else:
        uploaded_file = st.file_uploader("Upload Vendor CSV (Must contain criteria C1-C12 and profile parameters)", type=['csv'])
        if uploaded_file is not None:
            user_csv = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(user_csv)} records for scoring.")

# -------------------------------------------------------------
# TAB 5: SUPPLIER DIRECTORY
# -------------------------------------------------------------
with tab_directory:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    
    f_c1, f_c2, f_c3 = st.columns(3)
    with f_c1:
        sel_reg = st.multiselect("Region Filter", options=list(df_raw['region'].unique()), default=list(df_raw['region'].unique()))
    with f_c2:
        sel_cat = st.multiselect("Category Filter", options=list(df_raw['Category'].unique()), default=list(df_raw['Category'].unique()))
    with f_c3:
        sel_trend = st.multiselect("Contract Decision Filter", options=list(df_raw['Business trend'].unique()), default=list(df_raw['Business trend'].unique()))

    subset_df = df_raw[
        (df_raw['region'].isin(sel_reg)) &
        (df_raw['Category'].isin(sel_cat)) &
        (df_raw['Business trend'].isin(sel_trend))
    ]

    st.markdown(f"**Found `{len(subset_df)}` matching records in historical database:**")
    st.dataframe(subset_df[['eval_id', 'hotel_name', 'region', 'Category', 'supplier_tier', 'months_as_supplier', 'lead_time_days', 'previous_complaints', 'compliance_status', 'Business trend']], use_container_width=True)

    csv_data = subset_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Filtered Directory CSV",
        data=csv_data,
        file_name='filtered_hotel_supplier_directory.csv',
        mime='text/csv'
    )

# -------------------------------------------------------------
# TAB 6: STRATEGIC GOVERNANCE POLICY
# -------------------------------------------------------------
with tab_policy:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="surface-card">
        <span style="font-size: 1.15rem; font-weight: 700; color: #0f172a;">Strategic Procurement Governance Policy</span>
        <div style="font-size: 0.85rem; color: #64748b; margin-top: 4px;">
            Empirical decision thresholds for hotel general managers, procurement committees, and board governance.
        </div>
    </div>
    """, unsafe_allow_html=True)

    p_col1, p_col2 = st.columns(2)
    
    with p_col1:
        st.markdown("""
        <div style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 18px; border-radius: 6px; margin-bottom: 16px;">
            <div style="font-weight: 700; color: #166534; font-size: 0.95rem; margin-bottom: 6px;">QUADRANT I: CORE GATEKEEPERS (NON-NEGOTIABLE)</div>
            <div style="font-size: 0.85rem; color: #1e293b; line-height: 1.5;">
                <strong>Primary Factors:</strong> Food Safety & Hygiene (C1), Product Quality & Consistency (C2), Pricing Terms (C6)<br><br>
                <strong>Policy Mandate:</strong> Absolute disqualification threshold. Any vendor scoring below <strong>5.0 / 7.0</strong> on hygiene certifications or batch consistency must be excluded from tender shortlists regardless of price discounts.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style="background: #eff6ff; border: 1px solid #bfdbfe; padding: 18px; border-radius: 6px;">
            <div style="font-weight: 700; color: #1e40af; font-size: 0.95rem; margin-bottom: 6px;">QUADRANT II: LATENT DECISIVE DRIVERS (COMPETITIVE ADVANTAGE)</div>
            <div style="font-size: 0.85rem; color: #1e293b; line-height: 1.5;">
                <strong>Primary Factors:</strong> Credit Terms Flexibility (C7), IoT Traceability (C8), Financial Solvency (C5), Disaster Recovery (C12)<br><br>
                <strong>Policy Mandate:</strong> Critical resilience differentiators in Bangladesh. Mandate <strong>30-45 day credit payment terms</strong> and contingency transport plans for national strikes (hartals) and monsoon flood disruptions.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with p_col2:
        st.markdown("""
        <div style="background: #fffbeb; border: 1px solid #fde68a; padding: 18px; border-radius: 6px; margin-bottom: 16px;">
            <div style="font-weight: 700; color: #92400e; font-size: 0.95rem; margin-bottom: 6px;">QUADRANT III: SECONDARY OPERATIONAL FACTORS</div>
            <div style="font-size: 0.85rem; color: #1e293b; line-height: 1.5;">
                <strong>Primary Factors:</strong> Delivery Reliability (C3), Geographic Proximity (C9), Communication (C10)<br><br>
                <strong>Policy Mandate:</strong> While frequently emphasized in initial interviews, empirical predictive modeling shows near-property proximity is secondary to certified cold-chain vehicles. Manage delivery via safety stock buffers.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 18px; border-radius: 6px;">
            <div style="font-weight: 700; color: #475569; font-size: 0.95rem; margin-bottom: 6px;">QUADRANT IV: COMMODITY DIFFERENTIATORS</div>
            <div style="font-size: 0.85rem; color: #1e293b; line-height: 1.5;">
                <strong>Primary Factors:</strong> Order Volume Flexibility (C4), Custom Packaging & Innovation (C11)<br><br>
                <strong>Policy Mandate:</strong> Standardized commodity supply. Do not pay commercial price premiums for bespoke packaging or minor customizations on routine hotel supplies.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="surface-card">
        <span style="font-weight: 700; font-size: 0.95rem; color: #0f172a;">Privacy-Preserving Federated Collaborative Intelligence</span>
        <div style="font-size: 0.85rem; color: #475569; margin-top: 6px; line-height: 1.6;">
            <strong>The Problem:</strong> Competing hotel chains cannot share proprietary supplier contract terms, confidential unit prices, or dispute records due to commercial secrecy.<br>
            <strong>The Solution:</strong> Under the HospitAI Federated Learning protocol, models are trained entirely on local hotel servers. Only encrypted numerical weights are shared with the central aggregator using <code>FedAvg</code>.<br>
            <strong>Result:</strong> Zero vendor pricing data leaves the property, achieving <strong>81.51% multi-class accuracy</strong> while guaranteeing total trade secret confidentiality.
        </div>
    </div>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Corporate Footer
# -----------------------------------------------------------------------------
st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
st.markdown(
    "<div style='text-align: center; color: #94a3b8; font-size: 0.8rem; border-top: 1px solid #e2e8f0; padding-top: 14px;'>"
    "HospitAI Procurement Intelligence &bull; Production Release v2.5.0 &bull; "
    "Hospitality Supply Chain Governance Platform for Bangladesh"
    "</div>",
    unsafe_allow_html=True
)
