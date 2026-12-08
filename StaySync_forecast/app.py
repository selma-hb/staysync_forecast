
import streamlit as st
import pandas as pd
import pickle
import plotly.graph_objects as go

from datetime import date, timedelta
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="StaySync Forecast",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

# Load trained model and metrics
with open(BASE_DIR / "model.pkl", "rb") as file:
    model = pickle.load(file)

with open(BASE_DIR / "metrics.pkl", "rb") as file:
    metrics = pickle.load(file)

# Sidebar
with st.sidebar:
    st.title("StaySync 360")
    st.caption("Intelligent Hospitality Solutions")
    st.divider()

    st.subheader("Model Performance")

    st.metric(
        "Mean Absolute Error",
        f"{metrics['mae']:.2f} pp"
    )

    st.metric(
        "R² Score",
        f"{metrics['r2']:.3f}"
    )

    st.metric(
        "Historical Records",
        metrics["training_records"]
        + metrics["testing_records"]
    )

    st.divider()
    st.caption("Technology: Random Forest Regression")
    st.caption("Dataset: Synthetic hotel booking data")

# Main page
st.title("StaySync Forecast")
st.markdown(
    "### Predict demand. Optimise operations."
)

st.write(
    "AI-powered hotel occupancy forecasting "
    "for smarter staffing, pricing and resource planning."
)

st.divider()

st.subheader("Generate an Occupancy Forecast")
st.caption("Demo hotel capacity: 100 rooms")

with st.form("forecast_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        forecast_date = st.date_input(
            "Forecast date",
            value=date.today() + timedelta(days=7)
        )

    with col2:
        advance_bookings = st.number_input(
            "Rooms booked seven days before arrival",
            min_value=0,
            max_value=100,
            value=60
        )

    with col3:
        special_event = st.selectbox(
            "Special event nearby?",
            ["No", "Yes"]
        )

    submitted = st.form_submit_button(
        "Generate AI Forecast",
        type="primary",
        use_container_width=True
    )

if submitted:

    # Prepare input for the trained AI model
    day_of_week = forecast_date.weekday()

    input_data = pd.DataFrame([{
        "month": forecast_date.month,
        "day_of_week": day_of_week,
        "weekend": int(day_of_week in [4, 5]),
        "special_event": int(special_event == "Yes"),
        "advance_bookings": advance_bookings
    }])

    # Generate live AI prediction
    prediction = model.predict(input_data)[0]
    prediction = max(0, min(100, prediction))

    occupied_rooms = round(prediction)
    available_rooms = 100 - occupied_rooms

    if prediction >= 85:
        demand = "High"
    elif prediction >= 65:
        demand = "Moderate"
    else:
        demand = "Low"

    st.divider()
    st.subheader("AI Forecast Results")

    st.caption(
        forecast_date.strftime("%A, %d %B %Y")
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Predicted Occupancy",
        f"{prediction:.1f}%"
    )

    b.metric("Occupied Rooms", occupied_rooms)
    c.metric("Available Rooms", available_rooms)
    d.metric("Demand Level", demand)

    chart_col, recommendation_col = st.columns(2)

    with chart_col:

        st.subheader("Occupancy Breakdown")

        fig = go.Figure(data=[go.Pie(
            labels=["Occupied Rooms", "Available Rooms"],
            values=[occupied_rooms, available_rooms],
            hole=0.72,
            marker=dict(
                colors=["#0D9488", "#DDE5ED"]
            )
        )])

        fig.add_annotation(
            text=f"{prediction:.1f}%",
            x=0.5,
            y=0.5,
            font_size=30,
            showarrow=False
        )

        fig.update_layout(
            height=330,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h")
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with recommendation_col:

        st.subheader("Operational Recommendations")

        if demand == "High":

            st.warning("High demand expected")

            st.write(
                "**Staffing:** Schedule additional "
                "reception and housekeeping staff."
            )

            st.write(
                "**Pricing:** Consider increasing "
                "room prices."
            )

            st.write(
                "**Operations:** Prepare for increased "
                "guest arrivals."
            )

        elif demand == "Moderate":

            st.info("Moderate demand expected")

            st.write(
                "**Staffing:** Maintain standard "
                "staffing levels."
            )

            st.write(
                "**Pricing:** Maintain regular prices."
            )

            st.write(
                "**Operations:** Monitor incoming "
                "reservations."
            )

        else:

            st.success("Low demand expected")

            st.write(
                "**Staffing:** Review staffing "
                "requirements."
            )

            st.write(
                "**Pricing:** Consider promotional "
                "offers."
            )

            st.write(
                "**Operations:** Consider scheduling "
                "maintenance activities."
            )

    st.divider()

    st.info(
        "Human oversight: All pricing, staffing and "
        "operational decisions require approval "
        "from the hotel manager."
    )

    st.caption(
        "Predictions are generated by a trained machine "
        "learning model. Recommendations use predefined "
        "business rules. This prototype uses synthetic data "
        "and is not validated for commercial use."
    )

st.divider()
st.caption(
    "StaySync 360 | AI-powered Hospitality Management"
)
