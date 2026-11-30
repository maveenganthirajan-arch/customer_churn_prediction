"""Streamlit dashboard: upload a customer CSV and predict who is likely to churn."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import churn_utils as cu

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Intelligence")
st.caption("Upload a customer CSV to estimate who is likely to leave, or explore the model and data.")


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the model for first use (takes a few seconds)...")
def get_model():
    return cu.load_or_train_model()


@st.cache_data
def load_training_data():
    return pd.read_csv(cu.DATA_PATH)


@st.cache_data(show_spinner="Scoring customers...")
def score_file(file_bytes, _model):
    # The leading underscore tells Streamlit not to hash the model object.
    return cu.score_upload(file_bytes, _model)


try:
    model = get_model()
except FileNotFoundError:
    st.error("Training data not found at `data/customer_churn.csv`. Run `python generate_data.py` first.")
    st.stop()

metrics = json.loads(cu.METRICS_PATH.read_text())
schema = cu.get_schema(model)

tab_upload, tab_single, tab_insights = st.tabs(
    ["📤 Upload CSV & predict", "👤 Single customer", "📊 Model & data insights"]
)

# ---------------------------------------------------------------------------
# Tab 1: upload a CSV and predict
# ---------------------------------------------------------------------------
with tab_upload:
    st.subheader("Predict churn for many customers at once")
    st.write("Upload a CSV with one row per customer. Every row is scored and you can download the results.")

    with st.expander("What should my CSV look like?"):
        st.dataframe(cu.describe_schema(schema), hide_index=True, width="stretch")
        st.caption(
            "Column names are not case-sensitive and extra columns are ignored. Values are matched to the "
            "categories seen in the training data automatically (for example `0/1` becomes `No/Yes`, "
            "`No internet service` becomes `No internet`). "
            "`customer_id` is optional but recommended. If your file also has a real `churn` column "
            "(Yes/No), the app will show how accurate the predictions were."
        )
        if cu.SAMPLE_UPLOAD_PATH.exists():
            st.download_button(
                "⬇️ Download a sample CSV to try",
                data=cu.SAMPLE_UPLOAD_PATH.read_bytes(),
                file_name="sample_customers.csv",
                mime="text/csv",
            )

    uploaded = st.file_uploader("Choose a customer CSV file", type=["csv"])

    if uploaded is None:
        st.info("👆 Upload a CSV file to see predictions. Open the section above to download a sample file.")
    else:
        try:
            scored = score_file(uploaded.getvalue(), model)
        except cu.InputError as exc:
            st.error(str(exc))
            scored = None

        if scored is not None:
            threshold = st.slider(
                "Churn decision threshold",
                min_value=0.05, max_value=0.95, value=0.50, step=0.05,
                help="A customer is labelled 'will churn' when their churn probability is at or above this "
                     "value. Lower it to catch more churners (more false alarms); raise it to be stricter.",
            )
            results = cu.build_results(scored, threshold)
            n_total = len(results)
            n_churn = int((results["predicted_churn"] == "Yes").sum())
            n_high = int((results["risk_level"] == "High").sum())

            if scored.warnings:
                with st.expander(f"⚠️ Data checks: {len(scored.warnings)} note(s) about your file", expanded=True):
                    for message in scored.warnings:
                        st.warning(message)

            if scored.conversions is not None and not scored.conversions.empty:
                n_values = int(scored.conversions["Rows"].sum())
                with st.expander(f"🔄 Values automatically converted to match the training data ({n_values:,} cells)"):
                    st.dataframe(scored.conversions, hide_index=True, width="stretch")
                    st.caption(
                        "Each uploaded value was matched to the closest category the model saw during training "
                        "before predicting. Your original file and the downloaded results keep your original values."
                    )

            st.success(f"Scored {n_total:,} customers from **{uploaded.name}**.")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Customers scored", f"{n_total:,}")
            m2.metric("Predicted to churn", f"{n_churn:,}")
            m2.caption(f"{n_churn / n_total:.1%} of customers")
            m3.metric("High-risk customers", f"{n_high:,}", help=f"Churn probability of {cu.HIGH_RISK:.0%} or more")
            m4.metric("Average churn probability", f"{scored.probabilities.mean():.1%}")

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Customers by risk level**")
                risk_counts = results["risk_level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
                st.bar_chart(
                    pd.DataFrame({"Risk level": risk_counts.index, "Customers": risk_counts.values}),
                    x="Risk level", y="Customers", sort=False,
                )
            with c_right:
                st.markdown("**Distribution of churn probability**")
                counts, edges = np.histogram(scored.probabilities, bins=10, range=(0, 1))
                labels = [f"{int(edges[i] * 100)}-{int(edges[i + 1] * 100)}%" for i in range(10)]
                st.bar_chart(
                    pd.DataFrame({"Churn probability": labels, "Customers": counts}),
                    x="Churn probability", y="Customers", sort=False,
                )

            st.markdown("### Predictions")
            st.caption("Sorted from highest to lowest churn risk. These are the people to contact first.")
            chosen = st.multiselect("Show risk levels", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
            shown = results[results["risk_level"].isin(chosen)]
            st.dataframe(
                shown,
                hide_index=True,
                width="stretch",
                column_config={
                    "churn_probability": st.column_config.ProgressColumn(
                        "churn_probability", format="percent", min_value=0.0, max_value=1.0
                    )
                },
            )

            d1, d2 = st.columns(2)
            d1.download_button(
                "⬇️ Download all predictions (CSV)",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )
            high_risk_only = results[results["risk_level"] == "High"]
            d2.download_button(
                "⬇️ Download high-risk customers only (CSV)",
                data=high_risk_only.to_csv(index=False).encode("utf-8"),
                file_name="high_risk_customers.csv",
                mime="text/csv",
                disabled=high_risk_only.empty,
                width="stretch",
            )

            evaluation = cu.evaluate(scored, threshold)
            if evaluation:
                with st.expander("📏 How accurate were the predictions on your file?"):
                    e1, e2, e3, e4, e5 = st.columns(5)
                    e1.metric("Accuracy", f"{evaluation['accuracy']:.1%}")
                    e2.metric("Precision", f"{evaluation['precision']:.1%}")
                    e3.metric("Recall", f"{evaluation['recall']:.1%}")
                    e4.metric("F1-score", f"{evaluation['f1_score']:.1%}")
                    e5.metric("ROC-AUC", "n/a" if evaluation["roc_auc"] is None else f"{evaluation['roc_auc']:.3f}")
                    st.dataframe(
                        pd.DataFrame(
                            evaluation["confusion"],
                            index=["Actually stayed", "Actually churned"],
                            columns=["Predicted stay", "Predicted churn"],
                        ),
                        width="stretch",
                    )
                    st.caption(
                        "Only meaningful if these customers were not part of the model's training data. "
                        "Scoring the original training file will look better than real-world performance."
                    )

            st.caption(
                "Predictions are probabilities, not certainties. The model was trained on a synthetic teaching "
                "dataset, so treat results as a demonstration, not real business guidance."
            )

# ---------------------------------------------------------------------------
# Tab 2: single customer
# ---------------------------------------------------------------------------
with tab_single:
    st.subheader("Predict churn for one customer")
    st.write("Enter a customer's details. The model returns an estimated probability, not a guarantee.")
    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        with a:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Has partner", ["No", "Yes"])
            dependents = st.selectbox("Has dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        with b:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            security = st.selectbox("Online security", ["Yes", "No", "No internet"])
            tech = st.selectbox("Tech support", ["Yes", "No", "No internet"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        with c:
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
            monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
            total = st.number_input("Total charges", min_value=0.0, max_value=20000.0, value=840.0, step=10.0)
            calls = st.slider("Customer support calls", 0, 10, 1)
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "gender": gender, "senior_citizen": senior, "partner": partner,
            "dependents": dependents, "tenure_months": tenure, "phone_service": phone,
            "internet_service": internet, "online_security": security, "tech_support": tech,
            "contract": contract, "paperless_billing": paperless, "payment_method": payment,
            "monthly_charges": monthly, "total_charges": total,
            "customer_support_calls": calls,
        }])
        probability = float(model.predict_proba(row)[0, 1])
        prediction = int(probability >= 0.5)
        risk = str(cu.risk_level(np.array([probability]))[0])
        x, y, z = st.columns(3)
        x.metric("Predicted churn", "Likely to churn" if prediction else "Likely to stay")
        y.metric("Estimated churn probability", f"{probability:.1%}")
        z.metric("Risk category", risk)
        st.progress(probability)
        if risk == "High":
            st.warning("Suggested action: contact the customer, understand concerns and consider a suitable retention offer.")
        elif risk == "Medium":
            st.info("Suggested action: monitor engagement and review support or billing issues.")
        else:
            st.success("Suggested action: continue normal customer engagement.")
        st.caption(
            "The 0.50 prediction threshold is a starter setting. A business should tune it based on "
            "retention costs and the cost of missing a customer who will churn."
        )

# ---------------------------------------------------------------------------
# Tab 3: model and data insights
# ---------------------------------------------------------------------------
with tab_insights:
    st.subheader("Model comparison")
    st.caption(f"Selected model: **{metrics['selected_model']}** (highest ROC-AUC on the held-out test set).")
    st.dataframe(pd.DataFrame(metrics["models"]).T, width="stretch")

    if cu.DATA_PATH.exists():
        df = load_training_data()
        churn_yes = int((df["churn"].str.lower() == "yes").sum())

        st.divider()
        st.subheader("Training data overview")
        k1, k2, k3 = st.columns(3)
        k1.metric("Total customers", f"{len(df):,}")
        k2.metric("Churned customers", f"{churn_yes:,}")
        k3.metric("Churn rate", f"{churn_yes / len(df) * 100:.1f}%")

        left, right = st.columns(2)
        with left:
            st.markdown("**Churn distribution**")
            counts = df["churn"].value_counts()
            fig, ax = plt.subplots()
            ax.bar(counts.index, counts.values)
            ax.set_ylabel("Customers")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.markdown("**Churn by contract**")
            churn_by_contract = pd.crosstab(df["contract"], df["churn"], normalize="index") * 100
            fig, ax = plt.subplots()
            churn_by_contract.plot(kind="bar", stacked=True, ax=ax)
            ax.set_ylabel("Percentage")
            ax.set_xlabel("Contract")
            ax.legend(title="Churn")
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("**Sample of the training data**")
        st.dataframe(df.head(25), width="stretch")
        st.caption("Teaching dataset: synthetic data generated for this portfolio project. It is not real customer information.")
