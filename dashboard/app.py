"""Customer Churn Prediction & AI-Powered Retention Strategy - Streamlit dashboard.

Run from the project root:   streamlit run dashboard/app.py

Paths and defaults come from config.yaml (via src.utils). Artefacts, in the order they are produced:
    python -m src.pipeline       -> data/processed/cleaned_data.csv
    python -m src.train_model    -> models/churn_model.joblib, metrics.json, data/processed/scored_customers.csv
    notebook 05                  -> scored_customers_explained.csv, models/segment_summary.csv, reports/retention_playbook.md
Without the notebook-05 artefacts the dashboard still works (segments are recomputed on the fly, per-customer drivers are blank).
The "prediction" tab calls the REAL trained model (no hard-coded rules).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.experiments import minimum_detectable_effect, sample_size_two_proportions
from src.feature_engineering import add_features
from src.utils import (DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, RISK_CUT, RetentionAssumptions, best_k, customer_value,
                       load_json, recommended_actions, targeting_curve)

st.set_page_config(page_title="Phân tích khách hàng rời bỏ", layout="wide")

LIFECYCLE = {"is_new_customer": "tenure", "tenure_group": "tenure"}
SEG_ORDER = ["High-Value · High-Risk", "Low-Value · High-Risk", "High-Value · Low-Risk", "Low-Value · Low-Risk"]
A0 = RetentionAssumptions()   # defaults from config.yaml -> retention


# --------------------------------------------------------------------------- #
# Loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_scored() -> tuple[pd.DataFrame, bool]:
    """Scored customers (+ notebook-05 explanations when available). Returns (frame, has_explanations)."""
    df = pd.read_csv(DATA_PROCESSED / "scored_customers.csv")
    expl_path = DATA_PROCESSED / "scored_customers_explained.csv"
    if not expl_path.exists():
        # Accept the Excel-ready replacement file distributed with the project.
        expl_path = DATA_PROCESSED / "scored_customers_explained_excel.csv"
    cols = ["segment", "driver_1", "driver_2", "driver_3", "recommended_action", "secondary_action"]
    if expl_path.exists():
        expl = pd.read_csv(expl_path, usecols=["customerID", *cols]).fillna("")
        df = df.merge(expl, on="customerID", how="left"); has = True
    else:                                   # degrade gracefully: recompute the quadrant, leave explanations blank
        hv = df.MonthlyCharges >= df.MonthlyCharges.median(); hr = df.churn_probability >= RISK_CUT
        df["segment"] = np.where(hv, "High-Value", "Low-Value") + " · " + np.where(hr, "High-Risk", "Low-Risk")
        for c in cols[1:]:
            df[c] = ""
        has = False
    df["TenureGroup"] = pd.cut(df.tenure, [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"]).astype(str)
    return df, has


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODELS_DIR / "churn_model.joblib")


@st.cache_data(show_spinner=False)
def load_meta() -> dict:
    return load_json(MODELS_DIR / "metrics.json")


@st.cache_resource(show_spinner=False)
def explainer_parts(_model, _train_rows: pd.DataFrame):
    """Pieces needed for exact linear SHAP of one customer: encoder, coefficients and the TRAIN mean of encoded features."""
    enc, clf = _model.estimator.named_steps["enc"], _model.estimator.named_steps["clf"]
    mean_enc = enc.transform(_model.frame(_train_rows)).mean()
    cat_cols = _model.cat_cols

    def parent_of(col: str) -> str:
        for c in sorted(cat_cols, key=len, reverse=True):
            if col.startswith(c + "_"):
                return LIFECYCLE.get(c, c)
        return LIFECYCLE.get(col, col)

    parents = pd.Series({c: parent_of(c) for c in mean_enc.index})
    return enc, clf, mean_enc, parents


try:
    DATA, HAS_EXPLAINED = load_scored(); MODEL = load_model(); META = load_meta()
except FileNotFoundError as e:
    st.error(f"Chưa có tệp kết quả cần thiết: `{e.filename}`. Mở Terminal tại thư mục dự án và chạy các lệnh sau:")
    st.code("python -m src.pipeline\npython -m src.train_model\n# Sau đó chạy notebook 05 để tạo phần giải thích và kế hoạch chăm sóc", language="bash")
    st.stop()
if not HAS_EXPLAINED:
    st.info("Chưa có kết quả giải thích theo từng khách. Chạy notebook 05 để tạo lý do dự đoán và gợi ý chăm sóc.")

EDGES = META["risk_tier_edges"]
base_rate = DATA.Churn.mean()

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("Bộ lọc")
contract_labels = {"Month-to-month": "Theo tháng", "One year": "Một năm", "Two year": "Hai năm"}
internet_labels = {"No": "Không dùng", "DSL": "DSL", "Fiber optic": "Cáp quang"}
risk_labels = {"Low": "Thấp", "Medium": "Trung bình", "High": "Cao"}
payment_labels = {
    "Bank transfer (automatic)": "Chuyển khoản tự động",
    "Credit card (automatic)": "Thẻ tự động",
    "Electronic check": "Séc điện tử",
    "Mailed check": "Séc gửi qua thư",
}
contracts = st.sidebar.multiselect("Thời hạn hợp đồng", sorted(DATA.Contract.unique()), default=sorted(DATA.Contract.unique()), format_func=lambda x: contract_labels.get(x, x))
internet = st.sidebar.multiselect("Dịch vụ Internet", sorted(DATA.InternetService.unique()), default=sorted(DATA.InternetService.unique()), format_func=lambda x: internet_labels.get(x, x))
payments = st.sidebar.multiselect("Cách thanh toán", sorted(DATA.PaymentMethod.unique()), default=sorted(DATA.PaymentMethod.unique()), format_func=lambda x: payment_labels.get(x, x))
tenure_rng = st.sidebar.slider("Thời gian sử dụng (tháng)", 0, int(DATA.tenure.max()), (0, int(DATA.tenure.max())))
tiers = st.sidebar.multiselect("Mức rủi ro dự đoán", ["Low", "Medium", "High"], default=["Low", "Medium", "High"], format_func=lambda x: risk_labels[x])

F = DATA[
    DATA.Contract.isin(contracts)
    & DATA.InternetService.isin(internet)
    & DATA.PaymentMethod.isin(payments)
    & DATA.tenure.between(*tenure_rng)
    & DATA.churn_risk_tier.isin(tiers)
]

st.sidebar.markdown("---")
st.sidebar.caption(f"Mô hình đang xem: **{META['champion']}** · ROC-AUC kiểm tra: **{META['test_metrics']['roc_auc']:.3f}**")
st.sidebar.caption("Dữ liệu mô phỏng tại một thời điểm; dùng để học và minh họa, chưa đại diện cho công ty thật.")

st.title("Phân tích khách hàng rời bỏ")
st.write("Xem nhóm khách có tỷ lệ rời bỏ cao, kiểm tra khả năng xếp hạng của mô hình và cân nhắc cách ưu tiên liên hệ.")
st.caption("Dữ liệu trong dashboard là dữ liệu mô phỏng. Các gợi ý chăm sóc và phép tính chi phí là giả định để tham khảo, chưa phải hiệu quả đã được kiểm chứng.")
if F.empty:
    st.warning("Bộ lọc hiện tại không có khách nào."); st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Số khách trong bộ lọc", f"{len(F):,}", help="Số dòng khách hàng đang hiển thị sau khi áp dụng bộ lọc.")
c2.metric("Tỷ lệ rời bỏ đã ghi nhận", f"{F.Churn.mean():.1%}", f"{F.Churn.mean() - base_rate:+.1%} so với toàn bộ dữ liệu", delta_color="off", help="Tỷ lệ nhãn churn trong dữ liệu mô phỏng, không phải dự báo tương lai.")
c3.metric("Điểm rủi ro trung bình", f"{F.churn_probability.mean():.1%}", help="Trung bình xác suất do mô hình dự đoán trong nhóm đang chọn.")
c4.metric("Cước tháng của khách đã rời đi", f"${F.loc[F.Churn == 1, 'MonthlyCharges'].sum():,.0f}", help="Tổng cước tháng ghi trong dữ liệu của các khách có nhãn churn.")
c5.metric("Cước tháng có rủi ro (ước tính)", f"${(F.churn_probability * F.MonthlyCharges).sum():,.0f}", help="Tổng xác suất churn nhân với cước tháng; đây không phải doanh thu chắc chắn sẽ mất.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Tình hình rời bỏ", "Ưu tiên liên hệ", "Xem một khách hàng", "Nhóm khách hàng", "Đánh giá mô hình"])

# --------------------------------------------------------------------------- #
# Tab 1 - EDA
# --------------------------------------------------------------------------- #
with tab1:
    def rate_chart(col, title, order=None):
        g = F.groupby(col).agg(churn=("Churn", "mean"), n=("Churn", "size")).reset_index()
        value_labels = {
            "Contract": {"Month-to-month": "Theo tháng", "One year": "Một năm", "Two year": "Hai năm"},
            "TenureGroup": {"0-6": "0–6", "7-12": "7–12", "13-24": "13–24", "25-48": "25–48", "49-72": "49–72"},
            "InternetService": {"No": "Không dùng", "DSL": "DSL", "Fiber optic": "Cáp quang"},
            "PaymentMethod": {"Bank transfer (automatic)": "Chuyển khoản tự động", "Credit card (automatic)": "Thẻ tự động", "Electronic check": "Séc điện tử", "Mailed check": "Séc gửi qua thư"},
        }
        labels = value_labels.get(col, {})
        g[col] = g[col].map(lambda value: labels.get(value, value))
        if order:
            order = [labels.get(value, value) for value in order]
            g[col] = pd.Categorical(g[col], order, ordered=True); g = g.sort_values(col)
        fig = px.bar(g, x=col, y="churn", text=g.apply(lambda r: f"{r.churn:.1%}<br>{r.n:,} khách", axis=1), title=title, color="churn", color_continuous_scale="Reds")
        fig.add_hline(y=base_rate, line_dash="dash", line_color="grey", annotation_text=f"Trung bình dữ liệu {base_rate:.1%}")
        fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False, yaxis_title="Tỷ lệ rời bỏ", xaxis_title="", height=360)
        fig.update_traces(textposition="outside"); return fig

    a, b = st.columns(2)
    a.plotly_chart(rate_chart("Contract", "Tỷ lệ rời bỏ theo thời hạn hợp đồng", ["Month-to-month", "One year", "Two year"]), width="stretch", alt="Tỷ lệ rời bỏ và số khách theo thời hạn hợp đồng")
    b.plotly_chart(rate_chart("TenureGroup", "Tỷ lệ rời bỏ theo thời gian sử dụng (tháng)", ["0-6", "7-12", "13-24", "25-48", "49-72"]), width="stretch", alt="Tỷ lệ rời bỏ và số khách theo thời gian sử dụng")
    a, b = st.columns(2)
    a.plotly_chart(rate_chart("InternetService", "Tỷ lệ rời bỏ theo dịch vụ Internet", ["No", "DSL", "Fiber optic"]), width="stretch", alt="Tỷ lệ rời bỏ và số khách theo dịch vụ Internet")
    b.plotly_chart(rate_chart("PaymentMethod", "Tỷ lệ rời bỏ theo cách thanh toán"), width="stretch", alt="Tỷ lệ rời bỏ và số khách theo cách thanh toán")

    heat = F.pivot_table(index="Contract", columns="InternetService", values="Churn", aggfunc="mean")
    fig = px.imshow(heat, text_auto=".1%", color_continuous_scale="Reds", aspect="auto", title="Tỷ lệ rời bỏ theo hợp đồng và dịch vụ Internet", labels={"x": "Dịch vụ Internet", "y": "Thời hạn hợp đồng", "color": "Tỷ lệ rời bỏ"})
    fig.update_layout(height=320, coloraxis_showscale=False); st.plotly_chart(fig, width="stretch", alt="Tỷ lệ rời bỏ theo tổ hợp hợp đồng và dịch vụ Internet")
    contract_rates = F.groupby("Contract", observed=True).agg(rate=("Churn", "mean"), n=("Churn", "size")).query("n >= 100").sort_values("rate", ascending=False)
    if not contract_rates.empty:
        high_group = contract_labels.get(contract_rates.index[0], contract_rates.index[0])
        high_rate = contract_rates.iloc[0]["rate"]
        st.info(f"**Nhận xét:** trong dữ liệu đang lọc, nhóm hợp đồng {high_group} có tỷ lệ rời bỏ cao nhất ({high_rate:.1%}; {int(contract_rates.iloc[0]['n']):,} khách). Biểu đồ cho biết các nhóm khác nhau thế nào, không chứng minh loại hợp đồng là nguyên nhân.")
    st.caption("Đọc tỷ lệ cùng số khách trên từng cột. Nhóm ít khách có thể dao động mạnh; các khác biệt này là tương quan, chưa phải nguyên nhân.")

# --------------------------------------------------------------------------- #
# Tab 2 - Campaign & ROI
# --------------------------------------------------------------------------- #
with tab2:
    st.subheader("Ước tính danh sách nên ưu tiên liên hệ")
    st.write("Điều chỉnh các giả định để xem quy mô danh sách và giá trị ước tính thay đổi ra sao. Kết quả này là mô phỏng trên dữ liệu có nhãn, không phải lợi nhuận thực tế hay dự báo chắc chắn.")
    st.info("Tỷ lệ khách được giữ lại nhờ ưu đãi hiện là giả định. Chỉ thử nghiệm A/B với nhóm đối chứng mới cho biết chiến dịch có tạo thêm khách ở lại hay không.")
    p1, p2, p3, p4, p5 = st.columns(5)
    A = RetentionAssumptions(
        contact_cost=p1.number_input("Chi phí liên hệ ($)", 0.5, 100.0, float(A0.contact_cost), 0.5),
        save_rate=p2.slider("Tỷ lệ giữ chân giả định", 0.02, 0.60, float(A0.save_rate), 0.01, help="Tỷ lệ khách có thể rời đi nhưng được giữ lại nhờ chiến dịch. Chưa được đo bằng thử nghiệm trong project này."),
        discount_pct=p3.slider("Mức giảm giá", 0.0, 0.40, float(A0.discount_pct), 0.01),
        nonchurner_take_rate=p4.slider("Tỷ lệ khách không rời đi vẫn nhận ưu đãi", 0.0, 1.0, float(A0.nonchurner_take_rate), 0.05),
        horizon_months=int(p5.number_input("Số tháng doanh thu", 3, 36, int(A0.horizon_months))))

    y, p, m = F.Churn.values, F.churn_probability.values, F.MonthlyCharges.values
    curve = targeting_curve(y, p, m, A); opt = best_k(curve); all_row = curve.iloc[-1]
    k = st.slider("Tỷ lệ khách trong nhóm lọc sẽ được liên hệ", 1, 100, int(round(opt.k * 100)), 1) / 100
    row = curve.iloc[int(round(k * 100)) - 1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Khách được chọn trong mô phỏng", f"{int(row.n_contacted):,}", help="Số dòng được chọn trong phép đánh giá hồi cứu trên toàn bộ nhóm lọc, gồm cả khách đã có nhãn rời bỏ.")
    m2.metric("Giá trị ròng mô phỏng", f"${row.net_value:,.0f}", f"{row.net_value - all_row.net_value:+,.0f} so với liên hệ tất cả")
    m3.metric("Tỷ lệ rời đi trong danh sách", f"{row.precision:.1%}", help="Trong số người được chọn, tỷ lệ đã có nhãn churn trong dữ liệu.")
    m4.metric("Tổng số khách rời đi được tìm thấy", f"{row.recall:.1%}", help="Tỷ lệ khách churn trong dữ liệu được đưa vào danh sách liên hệ.")

    fig = go.Figure()
    fig.add_scatter(x=curve.k, y=curve.net_value, name="Ưu tiên theo điểm rủi ro", line=dict(width=3))
    fig.add_scatter(x=curve.k, y=curve.random_net_value, name="Chọn ngẫu nhiên để so sánh", line=dict(dash="dot", color="grey"))
    fig.add_vline(x=opt.k, line_dash="dash", line_color="crimson", annotation_text=f"cao nhất theo giả định: {opt.k:.0%}")
    fig.add_vline(x=k, line_color="black", line_width=1)
    fig.update_layout(title="Giá trị mô phỏng theo tỷ lệ khách được liên hệ", xaxis_tickformat=".0%", xaxis_title="Tỷ lệ khách được chọn", yaxis_title="Giá trị ròng giả định (USD)", height=380)
    st.plotly_chart(fig, width="stretch", alt="Giá trị ròng mô phỏng khi tăng tỷ lệ khách được chọn theo điểm rủi ro")
    st.info(f"**Cách đọc:** với các giả định đang chọn, mức {opt.k:.0%} cho giá trị ròng mô phỏng cao nhất (${opt.net_value:,.0f}). So sánh này giúp hiểu tác động của giả định; chưa chứng minh chiến dịch thật sẽ sinh ra số tiền đó.")

    st.subheader("Danh sách minh họa: khách chưa có nhãn rời bỏ")
    st.caption(
        "Đường giá trị phía trên là backtest hồi cứu trên cả khách đã rời đi và khách còn lại. "
        "Bảng này chỉ lấy hồ sơ có Churn = 0 trong snapshot để tránh đưa khách đã rời đi vào danh sách chăm sóc. "
        "Do dữ liệu không có mốc thời gian chấm điểm, đây vẫn chỉ là minh họa, chưa phải danh sách chiến dịch có thể triển khai."
    )
    active_demo = F.loc[F.Churn.eq(0)].copy()
    demo_n = min(int(round(k * len(active_demo))), len(active_demo))
    if active_demo.empty:
        st.info("Bộ lọc hiện tại không còn hồ sơ có nhãn Churn = 0 để minh họa danh sách.")
    else:
        ev = customer_value(active_demo.churn_probability, active_demo.MonthlyCharges, A)
        worklist = active_demo.assign(ev_if_contacted=ev).sort_values("churn_probability", ascending=False).head(demo_n)
        cols = ["customerID", "churn_probability", "churn_risk_tier", "segment", "MonthlyCharges", "Contract", "InternetService", "tenure", "driver_1", "driver_2", "recommended_action", "ev_if_contacted"]
        display_names = {"customerID": "Mã khách", "churn_probability": "Điểm rủi ro", "churn_risk_tier": "Mức rủi ro", "segment": "Nhóm khách", "MonthlyCharges": "Cước tháng (USD)", "Contract": "Hợp đồng", "InternetService": "Dịch vụ Internet", "tenure": "Thời gian sử dụng (tháng)", "driver_1": "Yếu tố liên quan 1", "driver_2": "Yếu tố liên quan 2", "recommended_action": "Gợi ý liên hệ", "ev_if_contacted": "Giá trị ước tính (USD)"}
        visible_list = worklist[cols].rename(columns=display_names)
        st.caption(f"Có {demo_n:,} hồ sơ trong danh sách minh họa (tương đương {k:.0%} hồ sơ còn nhãn ở lại sau khi lọc). Bảng xem trước hiển thị tối đa 200 dòng; CSV tải xuống gồm toàn bộ danh sách. Gợi ý chỉ là điểm bắt đầu để nhân viên tìm hiểu nhu cầu.")
        st.dataframe(visible_list.head(200).style.format({"Điểm rủi ro": "{:.1%}", "Cước tháng (USD)": "${:.2f}", "Giá trị ước tính (USD)": "${:.0f}"}), width="stretch", height=300, alt="Hồ sơ khách chưa churn, sắp xếp theo điểm rủi ro giảm dần")
        st.download_button("Tải danh sách CSV mở bằng Excel", visible_list.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"), "danh_sach_uu_tien.csv", "text/csv")

    with st.expander("Thiết kế thử nghiệm A/B"):
        st.caption("Dùng cùng công thức với notebook 07. Câu hỏi: *cần bao nhiêu khách để biết ưu đãi có thật sự giữ được khách?*")
        aud_n = int(row.n_contacted)
        aud_churn = float(F.sort_values("churn_probability", ascending=False).head(aud_n).Churn.mean())
        e1, e2, e3, e4 = st.columns(4)
        base_c = e1.number_input("Churn nền của nhóm được liên hệ", 0.05, 0.95, round(aud_churn, 3), 0.01, help="Mặc định = churn thực tế của top-k đang chọn ở trên.")
        cost_per = e2.number_input("Chi phí ưu đãi / khách ($)", 0.0, 500.0, 40.0, 5.0)
        power = e3.select_slider("Power", [0.7, 0.8, 0.9, 0.95], value=0.8)
        alpha = e4.select_slider("α (hai phía)", [0.01, 0.05, 0.10], value=0.05)
        avg_m = float(F.sort_values("churn_probability", ascending=False).head(aud_n).MonthlyCharges.mean())
        breakeven = cost_per / (avg_m * A.horizon_months)                         # giảm churn tối thiểu để hòa vốn (tuyệt đối)
        can_n = aud_n // 2                                                        # chia 50/50 toàn bộ nhóm
        mde_feasible = minimum_detectable_effect(base_c, can_n, alpha, power)
        need = sample_size_two_proportions(base_c, base_c - breakeven, alpha, power) if breakeven < base_c else None
        q1, q2, q3 = st.columns(3)
        q1.metric("Giảm churn tối thiểu để hòa vốn", f"{breakeven * 100:.2f} điểm %", help="= chi phí ÷ (cước TB × số tháng doanh thu)")
        q2.metric("MDE khả thi (chia 50/50 toàn bộ nhóm)", f"{mde_feasible * 100:.2f} điểm %", help=f"Với {can_n:,} khách mỗi nhánh")
        q3.metric("Khách / nhánh để phát hiện mức hòa vốn", f"{need:,}" if need else "n/a", f"có {can_n:,}" if need else None, delta_color="off")
        if need is None or breakeven > 0.5 * base_c:
            st.warning("Chi phí quá cao so với giá trị giữ khách: ưu đãi phải cắt **hơn một nửa** churn nền mới hòa vốn – không thực tế. Giảm chi phí ưu đãi hoặc nhắm nhóm có cước/rủi ro cao hơn.")
        elif need <= can_n:
            st.success(f"Kiểm chứng được: cần {need:,}/nhánh, đang có {can_n:,}. Giữ holdout ≈ {max(0.1, need / aud_n):.0%} khách (tối thiểu) và chốt cỡ mẫu **trước** khi chạy.")
        else:
            st.error(f"Một A/B đơn lẻ **không đủ sức** chứng minh hòa vốn (cần {need:,}/nhánh, có {can_n:,}). Hãy gộp nhiều đợt, nhắm nhóm hẹp hơn có hiệu ứng lớn hơn, "
                     f"hoặc chấp nhận quyết định dựa trên chi phí thấp + theo dõi liên tục. Hiệu ứng nhỏ nhất phát hiện được hiện là {mde_feasible * 100:.1f} điểm % (> mức hòa vốn {breakeven * 100:.2f}).")

# --------------------------------------------------------------------------- #
# Tab 3 - single customer (real model)
# --------------------------------------------------------------------------- #
with tab3:
    st.subheader("Thử xem mô hình đánh giá một hồ sơ khách hàng")
    st.write("Nhập thông tin giả lập để xem mô hình ước tính rủi ro và những đặc điểm làm điểm số tăng hoặc giảm. Kết quả không phải kết luận chắc chắn về một người thật.")
    d = DATA
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Giới tính", ["Female", "Male"], format_func=lambda x: {"Female": "Nữ", "Male": "Nam"}[x]); senior = st.selectbox("Khách từ 65 tuổi trở lên", [0, 1], format_func=lambda x: "Có" if x else "Không")
        partner = st.selectbox("Có bạn đời trong tài khoản", ["No", "Yes"], format_func=lambda x: "Có" if x == "Yes" else "Không"); dependents = st.selectbox("Có người phụ thuộc", ["No", "Yes"], format_func=lambda x: "Có" if x == "Yes" else "Không")
        tenure = st.slider("Thời gian sử dụng (tháng)", 0, 72, 6)
    with c2:
        phone = st.selectbox("Đang dùng dịch vụ điện thoại", ["Yes", "No"], format_func=lambda x: "Có" if x == "Yes" else "Không")
        multi = st.selectbox("Có nhiều đường dây", ["No", "Yes"], format_func=lambda x: "Có" if x == "Yes" else "Không") if phone == "Yes" else "No phone service"
        inet = st.selectbox("Dịch vụ Internet", ["Fiber optic", "DSL", "No"], format_func=lambda x: {"Fiber optic": "Cáp quang", "DSL": "DSL", "No": "Không dùng"}[x])
        addons = {}
        if inet != "No":
            for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
                friendly_addon = {"OnlineSecurity": "Bảo mật trực tuyến", "OnlineBackup": "Sao lưu trực tuyến", "DeviceProtection": "Bảo vệ thiết bị", "TechSupport": "Hỗ trợ kỹ thuật", "StreamingTV": "Truyền hình trực tuyến", "StreamingMovies": "Phim trực tuyến"}[name]
                addons[name] = st.selectbox(friendly_addon, ["No", "Yes"], format_func=lambda x: "Có" if x == "Yes" else "Không", key=f"a_{name}")
        else:
            for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
                addons[name] = "No internet service"
            st.caption("Không dùng Internet nên các dịch vụ bổ sung được đặt là không sử dụng.")
    with c3:
        contract = st.selectbox("Thời hạn hợp đồng", ["Month-to-month", "One year", "Two year"], format_func=lambda x: {"Month-to-month": "Theo tháng", "One year": "Một năm", "Two year": "Hai năm"}[x])
        paperless = st.selectbox("Nhận hóa đơn điện tử", ["Yes", "No"], format_func=lambda x: "Có" if x == "Yes" else "Không")
        payment_labels = {"Bank transfer (automatic)": "Chuyển khoản tự động", "Credit card (automatic)": "Thẻ tín dụng tự động", "Electronic check": "Séc điện tử", "Mailed check": "Séc gửi qua thư"}
        payment_options = sorted(d.PaymentMethod.unique())
        payment = st.selectbox("Cách thanh toán", payment_options, index=payment_options.index("Electronic check"), format_func=lambda x: payment_labels.get(x, x))
        lo, hi = (18.5, 46.5) if inet == "No" else (47.0, 118.75)
        monthly = st.number_input("Cước tháng (USD)", float(lo), float(hi), float(min(max(100.0, lo), hi)), 0.25,
                                  help="Khoảng giá theo loại Internet có trong dữ liệu. Bộ dữ liệu này bị giới hạn mức cước cao nhất.")

    row_df = pd.DataFrame([{"customerID": "NEW", "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents, "tenure": tenure,
                            "PhoneService": phone, "MultipleLines": multi, "InternetService": inet, **addons, "Contract": contract,
                            "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly,
                            "TotalCharges": round(max(tenure, 1) * monthly, 2), "Churn": 0}])
    row_df = add_features(row_df)
    prob = float(MODEL.predict_proba(row_df)[0])
    tier = "Low" if prob <= EDGES[0] else ("Medium" if prob <= EDGES[1] else "High")

    # exact linear SHAP for this customer: coef * (x - train mean)
    train_rows = DATA[DATA.split == "train_oof"]
    enc, clf, mean_enc, parents = explainer_parts(MODEL, train_rows)
    x = enc.transform(MODEL.frame(row_df)).iloc[0]
    contrib = pd.Series(clf.coef_[0] * (x.values - mean_enc.values), index=x.index).groupby(parents.reindex(x.index).values).sum().sort_values()
    feature_labels = {"Contract": "Thời hạn hợp đồng", "tenure": "Thời gian sử dụng", "InternetService": "Dịch vụ Internet", "PaymentMethod": "Cách thanh toán", "TechSupport": "Hỗ trợ kỹ thuật", "OnlineSecurity": "Bảo mật trực tuyến", "MonthlyCharges": "Cước tháng", "SeniorCitizen": "Độ tuổi", "Partner": "Bạn đời", "Dependents": "Người phụ thuộc", "PhoneService": "Dịch vụ điện thoại", "MultipleLines": "Nhiều đường dây", "PaperlessBilling": "Hóa đơn điện tử"}
    contrib.index = [feature_labels.get(name, name) for name in contrib.index]
    pos_drivers = [k_ for k_ in contrib.sort_values(ascending=False).index if contrib[k_] > 0.02]

    st.markdown("---")
    g1, g2 = st.columns([1, 2])
    with g1:
        tier_vi = {"Low": "Thấp", "Medium": "Trung bình", "High": "Cao"}[tier]
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number={"suffix": "%"}, title={"text": f"Ước tính rời bỏ · mức {tier_vi}"},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": {"Low": "#55A868", "Medium": "#DD8452", "High": "#C44E52"}[tier]},
                                              "steps": [{"range": [0, EDGES[0] * 100], "color": "#e8f3ea"}, {"range": [EDGES[0] * 100, EDGES[1] * 100], "color": "#fbeee0"}, {"range": [EDGES[1] * 100, 100], "color": "#f7dcdc"}],
                                              "threshold": {"line": {"color": "black", "width": 3}, "value": base_rate * 100}}))
        gauge.update_layout(height=280, margin=dict(t=60, b=10)); st.plotly_chart(gauge, width="stretch", alt="Xác suất churn ước tính cho hồ sơ khách minh họa")
        st.caption(f"Vạch đen là tỷ lệ rời bỏ trung bình trong dữ liệu ({base_rate:.1%}). Mô hình chỉ ước tính xác suất, không xác nhận nguyên nhân.")
        ev1 = float(customer_value(prob, monthly, A0))
        st.metric("Giá trị ước tính nếu liên hệ", f"${ev1:,.0f}", help="Phép tính dùng giả định trong config.yaml; chưa được kiểm chứng bằng chiến dịch thật.")
    with g2:
        top = pd.concat([contrib.head(4), contrib.tail(6)]).drop_duplicates()
        fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=["#55A868" if v < 0 else "#C44E52" for v in top.values]))
        fig.update_layout(title="Đặc điểm làm điểm rủi ro tăng hoặc giảm", height=330, xaxis_title="Mức đóng góp so với hồ sơ trung bình của tập huấn luyện", margin=dict(t=50))
        st.plotly_chart(fig, width="stretch", alt="Các đặc điểm làm điểm dự đoán của hồ sơ tăng hoặc giảm")
    st.caption("Biểu đồ giải thích cách mô hình tính điểm, không chứng minh các đặc điểm này gây ra việc rời bỏ.")
    st.markdown("**Gợi ý để nhân viên bắt đầu trao đổi (cần kiểm chứng):**")
    for act in recommended_actions(pos_drivers, 2):
        st.markdown(f"- {act}")
    if tier == "Low":
        st.caption("Rủi ro thấp: theo mô hình chi phí, ưu đãi trực tiếp cho nhóm này thường có giá trị kỳ vọng ≈ 0 hoặc âm. Nên giữ nguyên trải nghiệm.")

# --------------------------------------------------------------------------- #
# Tab 4 - segments & playbook
# --------------------------------------------------------------------------- #
with tab4:
    st.subheader("Bốn nhóm theo giá trị cước và điểm rủi ro")
    st.write("Chia khách thành bốn nhóm để cân nhắc mức ưu tiên. Đây là quy tắc chia theo trung vị cước và ngưỡng rủi ro, không phải kết quả phân cụm K-Means.")
    segment_names = {"High-Value · High-Risk": "Cước cao · Rủi ro cao", "Low-Value · High-Risk": "Cước thấp · Rủi ro cao", "High-Value · Low-Risk": "Cước cao · Rủi ro thấp", "Low-Value · Low-Risk": "Cước thấp · Rủi ro thấp"}
    seg_path = MODELS_DIR / "segment_summary.csv"
    if seg_path.exists():
        seg = pd.read_csv(seg_path, index_col=0).loc[SEG_ORDER]
        show = seg[["n", "share_customers", "mean_p", "actual_churn", "avg_monthly", "share_of_lost_mrr", "ev_per_contact"]].rename(columns={
            "n": "Số khách", "share_customers": "% tổng khách", "mean_p": "Điểm rủi ro TB", "actual_churn": "Tỷ lệ đã rời bỏ", "avg_monthly": "Cước tháng TB (USD)",
            "share_of_lost_mrr": "% cước đã mất", "ev_per_contact": "Giá trị mô phỏng mỗi lần liên hệ (USD)"})
        show.index = [segment_names.get(name, name) for name in show.index]
        st.dataframe(show.style.format({"% tổng khách": "{:.1%}", "Điểm rủi ro TB": "{:.1%}", "Tỷ lệ đã rời bỏ": "{:.1%}", "Cước tháng TB (USD)": "{:.1f}", "% cước đã mất": "{:.1%}", "Giá trị mô phỏng mỗi lần liên hệ (USD)": "{:.1f}"}), width="stretch", alt="So sánh bốn phân khúc theo quy mô, churn thực tế và giá trị mô phỏng")
        st.info("**Cách dùng bảng:** so sánh quy mô từng nhóm, điểm rủi ro và tỷ lệ churn đã ghi nhận. Giá trị liên hệ dựa trên giả định; chưa phải hiệu quả chiến dịch đo được.")
    s = DATA.sample(min(4000, len(DATA)), random_state=1).copy()
    s["Nhóm khách"] = s.segment.map(segment_names if seg_path.exists() else {})
    fig = px.scatter(s, x="MonthlyCharges", y="churn_probability", color="Nhóm khách", opacity=.5,
                     title="Điểm rủi ro theo cước tháng (mẫu tối đa 4.000 khách)", labels={"churn_probability": "Điểm rủi ro ước tính", "MonthlyCharges": "Cước tháng (USD)", "segment": "Nhóm khách"})
    fig.add_hline(y=RISK_CUT, line_dash="dash"); fig.add_vline(x=float(DATA.MonthlyCharges.median()), line_dash="dash"); fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch", alt="Điểm rủi ro theo cước tháng, phân màu theo phân khúc khách")
    st.markdown("---")
    pb = REPORTS_DIR / "retention_playbook.md"
    st.markdown(pb.read_text(encoding="utf-8") if pb.exists() else "_Chưa có kế hoạch chăm sóc. Chạy notebook 05 để tạo báo cáo._")

# --------------------------------------------------------------------------- #
# Tab 5 - about
# --------------------------------------------------------------------------- #
with tab5:
    st.subheader("Mô hình dự đoán được đến đâu?")
    st.write("Các kết quả bên dưới dùng tập kiểm tra được giữ riêng khi huấn luyện. Chúng mô tả dữ liệu mô phỏng hiện có, không đảm bảo hiệu năng trên dữ liệu của doanh nghiệp.")
    cv = pd.DataFrame(META["cv"]).T.rename(columns={"cv_auc_mean": "ROC-AUC trung bình (5 phần)", "cv_auc_std": "Độ lệch giữa các phần", "pr_auc": "PR-AUC", "brier": "Sai số Brier"})
    tm = META["test_metrics"]
    st.dataframe(cv.style.format("{:.4f}"), width="stretch", alt="So sánh ROC-AUC, PR-AUC và Brier giữa các mô hình qua cross-validation")
    st.write(f"Mô hình được chọn: **{META['champion']}**. Trên tập kiểm tra, ROC-AUC **{tm['roc_auc']:.3f}**, PR-AUC **{tm['pr_auc']:.3f}**, sai số Brier **{tm['brier']:.3f}**. Trong 20% khách điểm cao nhất, {tm['precision_top20']:.1%} đã rời bỏ trong dữ liệu (mức chung {base_rate:.1%}).")

    test_rows = DATA[DATA["split"] == "test"] if "split" in DATA.columns else DATA
    cutoff = float(tm.get("threshold", 0.5))
    y_test = test_rows["Churn"].astype(int).to_numpy()
    y_hat = (test_rows["churn_probability"].to_numpy() >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_hat, labels=[0, 1]).ravel()
    test_n = len(y_test)
    cmat = pd.DataFrame([[tn, fp], [fn, tp]], index=["Thực tế: ở lại", "Thực tế: đã rời đi"], columns=["Dự đoán: ở lại", "Dự đoán: sẽ rời đi"])
    st.markdown("#### Ma trận nhầm lẫn")
    st.caption(f"Ngưỡng phân loại: {cutoff:.3f}. Hàng là kết quả ghi nhận; cột là dự đoán. Ô ngoài đường chéo là các trường hợp mô hình phân loại nhầm.")
    st.dataframe(cmat, width="stretch", alt="Ma trận nhầm lẫn của mô hình trên tập kiểm tra")
    st.write(f"Ở ngưỡng này, mô hình tìm đúng **{tp:,}** khách đã rời đi; đưa nhầm **{fp:,}** khách vẫn ở lại vào danh sách rủi ro; và bỏ sót **{fn:,}** khách đã rời đi. Tổng tập kiểm tra: {test_n:,} khách.")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Precision", f"{tm['precision']:.1%}", help="Trong các khách mô hình cảnh báo, tỷ lệ đã churn.")
    p2.metric("Recall", f"{tm['recall']:.1%}", help="Trong các khách đã churn, tỷ lệ mô hình tìm được.")
    p3.metric("F1", f"{tm['f1']:.3f}", help="Tóm tắt Precision và Recall tại ngưỡng đang hiển thị.")
    p4.metric("Accuracy", f"{(tp + tn) / max(test_n, 1):.1%}", help="Tỷ lệ dự đoán đúng tổng thể; đọc cùng Precision/Recall vì số khách ở lại và rời đi không bằng nhau.")
    st.info("**Diễn giải:** ROC-AUC đánh giá khả năng xếp hạng qua nhiều ngưỡng. Precision, Recall, F1 và ma trận nhầm lẫn phụ thuộc ngưỡng đang chọn. Top 20% là cách chọn danh sách theo năng lực liên hệ, nên kết quả của nó khác với phân loại cả tập.")
    st.warning("**Giới hạn cần nhớ:** dữ liệu mô phỏng tại một thời điểm, không có lịch sử hành vi; mức cước bị giới hạn ở 118,75 USD; và mô hình dự đoán rủi ro chứ không cho biết ưu đãi có giữ được khách hay không. Chi phí/giá trị chiến dịch là giả định, cần thử nghiệm A/B để xác nhận.")
