import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Page Configuration
st.set_page_config(
    page_title="Delivery Time Prediction Dashboard",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.main{
    background:#F8FAFC;
}

h1,h2,h3{
    color:#1F2937;
}

section[data-testid="stSidebar"]{
    background:#0F172A;
}

section[data-testid="stSidebar"] *{
    color:white;
}

.metric-card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 2px 10px rgba(0,0,0,.1);
    text-align:center;
}

.hero{
    background: linear-gradient(90deg,#0B7A75,#0A6B67);
    color:white;
    padding:35px;
    border-radius:20px;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:20px;
}

</style>
""",unsafe_allow_html=True)

st.sidebar.image(
    "https://img.icons8.com/color/96/delivery.png",
    width=80
)


# Load Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("Food_Delivery_Cleaned_Final.csv")   
    return df

df = load_data()

rf_model = joblib.load("random_forest_model.pkl")
feature_names = joblib.load("feature_names.pkl")
encoders = joblib.load("label_encoders.pkl")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "",
    [
        "🏠 Home",
        "📈 EDA",
        "🤖 ML Models",
        "⭐ Feature Importance",
        "🎯 Prediction",
        "💡 Business Insights & Recommendation",
        
    ]
)

if page == "🏠 Home":

    st.markdown("""
    <div class='hero'>
        <h1>🚚 Delivery Time Prediction Dashboard</h1>
        <p style="font-size:20px;">
            Predicting Food Delivery Time using Data Analytics and Machine Learning
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 📊 Dashboard Overview")

    total_orders = len(df)
    avg_delivery = df["Time_taken(min)"].mean()
    avg_rating = df["Delivery_person_Ratings"].mean()
    avg_distance = df["Distance_km"].mean()
    avg_prep = df["Prep_Time_min"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("📦 Total Orders", f"{total_orders:,}")

    c2.metric(
    "⏱ Avg Delivery",
    f"{avg_delivery:.2f} min"
    )

    c3.metric(
    "⭐ Avg Rating",
    f"{avg_rating:.2f}"
    )

    c4.metric(
    "📍 Avg Distance",
    f"{avg_distance:.2f} km"
    )

    c5.metric(
    "🍔 Avg Prep Time",
    f"{avg_prep:.2f} min"
    )

    st.markdown("---")

    left, right = st.columns([2,1])

    with left:
        st.subheader("📖 Project Summary")

        st.write("""
        This project focuses on predicting food delivery time using Machine Learning.
        The dataset was cleaned, preprocessed, and analyzed to identify the factors
        that influence delivery duration. Multiple regression models were trained and
        evaluated to determine the most accurate prediction model.

        The dashboard provides interactive visualizations, model performance
        comparison, delivery time prediction, and business insights to support
        better operational decision-making.
        """)

elif page == "📈 EDA":

    # ===========================
    # Header
    # ===========================
    st.markdown("""
    <div style="
        background:#0B7A75;
        padding:15px;
        border-radius:10px;
        text-align:center;
        color:white;
        font-size:32px;
        font-weight:bold;">
        🚚 Delivery Performance Dashboard
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # ===========================
    # Filters
    # ===========================

    city = st.sidebar.multiselect(
        "🏙️ Select City",
        sorted(df["City"].unique()),
        default=sorted(df["City"].unique())
    )

    traffic = st.sidebar.multiselect(
        "🚦 Traffic Density",
        sorted(df["Road_traffic_density"].unique()),
        default=sorted(df["Road_traffic_density"].unique())
    )

    weather = st.sidebar.multiselect(
        "🌦️ Weather",
        sorted(df["Weatherconditions"].unique()),
        default=sorted(df["Weatherconditions"].unique())
    )

    festival = st.sidebar.multiselect(
        "🎉 Festival",
        sorted(df["Festival"].unique()),
        default=sorted(df["Festival"].unique())
    )

    filtered_df = df[
        (df["City"].isin(city)) &
        (df["Road_traffic_density"].isin(traffic)) &
        (df["Weatherconditions"].isin(weather)) &
        (df["Festival"].isin(festival))
    ]
    col1, col2 = st.columns(2)

    traffic_df = (
    filtered_df.groupby("Road_traffic_density")["Time_taken(min)"]
    .mean()
    .reset_index()
    )

    fig1 = px.bar(
    traffic_df,
    x="Road_traffic_density",
    y="Time_taken(min)",
    color_discrete_sequence=["#0B7A75"],
    text_auto=".1f",
    title="Delivery Time by Traffic Density"
    )

    fig1.update_layout(
    height=320,
    showlegend=False,
    margin=dict(l=20,r=20,t=50,b=20)
    )

    with col1:
        st.plotly_chart(
        fig1,
        use_container_width=True,
        config={"displayModeBar":False}
        )

    weather_df = (
        filtered_df.groupby("Weatherconditions")["Time_taken(min)"]
        .mean()
        .reset_index()
        )

    fig2 = px.bar(
        weather_df,
        x="Weatherconditions",
        y="Time_taken(min)",
        color_discrete_sequence=["#0B7A75"],
        text_auto=".1f",
        title="Delivery Time by Weather"
        )

    fig2.update_layout(
        height=320,
        showlegend=False,
        margin=dict(l=20,r=20,t=50,b=20)
        )

    with col2:
        st.plotly_chart(
        fig2,
        use_container_width=True,
        config={"displayModeBar":False}
        )

    col3, col4 = st.columns(2)

    city_df = filtered_df["City"].value_counts().reset_index()
    city_df.columns = ["City","Orders"]

    fig3 = px.bar(
    city_df,
    x="City",
    y="Orders",
    color_discrete_sequence=["#0B7A75"],
    text_auto=True,
    title="Orders by City"
    )

    fig3.update_layout(
    height=320,
    showlegend=False,
    margin=dict(l=20,r=20,t=50,b=20)
    )

    with col3:
        st.plotly_chart(
        fig3,
        use_container_width=True,
        config={"displayModeBar":False}
        )

    vehicle_df = (
    filtered_df.groupby("Type_of_vehicle")["Time_taken(min)"]
    .mean()
    .reset_index()
    )

    fig4 = px.bar(
    vehicle_df,
    x="Type_of_vehicle",
    y="Time_taken(min)",
    color_discrete_sequence=["#0B7A75"],
    text_auto=".1f",
    title="Average Delivery Time by Vehicle Type"
    )

    fig4.update_layout(
    height=320,
    showlegend=False,
    margin=dict(l=20, r=20, t=50, b=20)
    )

    with col4:
        st.plotly_chart(
        fig4,
        use_container_width=True,
        config={"displayModeBar": False},
        key="vehicle_chart"
    )


    col5, col6 = st.columns(2)

    hour_df = (
    filtered_df.groupby("Order_Hour")["Time_taken(min)"]
    .mean()
    .reset_index()
    )

    fig5 = px.line(
    hour_df,
    x="Order_Hour",
    y="Time_taken(min)",
    markers=True,
    title="Delivery Time by Order Hour"
    )

    fig5.update_layout(
    height=320,
    margin=dict(l=20,r=20,t=50,b=20)
    )

    fig5.update_traces(
    line_color="#0B7A75",
    marker_color="#0B7A75"
    )

    with col5:
        st.plotly_chart(
        fig5,
        use_container_width=True,
        config={"displayModeBar":False}
        )

    
    col7, col8 = st.columns(2)

    festival_df = (
    filtered_df.groupby("Festival")["Time_taken(min)"]
    .mean()
    .reset_index()
    )

    fig7 = px.pie(
    festival_df,
    names="Festival",
    values="Time_taken(min)",
    hole=0.45,
    title="Delivery Time by Festival",
    color_discrete_sequence=["#0B7A75", "#4DB6AC"]
    )

    fig7.update_layout(height=320)

    with col7:
        st.plotly_chart(
        fig7,
        use_container_width=True,
        config={"displayModeBar":False}
    )


    weekday_df = (
    filtered_df.groupby("Order_Weekday")["Time_taken(min)"]
    .mean()
    .reset_index()
    )

    weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
    ]

    weekday_df["Order_Weekday"] = pd.Categorical(
    weekday_df["Order_Weekday"],
    categories=weekday_order,
    ordered=True
    )

    weekday_df = weekday_df.sort_values("Order_Weekday")

    fig8 = px.bar(
    weekday_df,
    x="Order_Weekday",
    y="Time_taken(min)",
    color_discrete_sequence=["#0B7A75"],
    text_auto=".1f",
    title="Delivery Time by Weekday"
    )

    fig8.update_layout(
    height=320,
    showlegend=False,
    margin=dict(l=20,r=20,t=50,b=20)
    )

    with col8:
        st.plotly_chart(
        fig8,
        use_container_width=True,
        config={"displayModeBar":False}
        )
elif page == "🤖 ML Models":

    st.title("🤖 Machine Learning Models")
    st.markdown("Compare the performance of the regression models used for delivery time prediction.")

    st.subheader("🏆 Best Model")

    c1, c2, c3 = st.columns(3)

    c1.metric("Best Model", "Random Forest")
    c2.metric("R² Score", "0.95")
    c3.metric("RMSE", "2.03")

    st.markdown("---")

    st.subheader("📋 Model Comparison")

    model_df = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "MAE": [
        3.85,
        1.92,
        1.41
    ],
    "RMSE": [
        5.12,
        2.74,
        2.03
    ],
    "R² Score": [
        0.78,
        0.92,
        0.95
    ]
    })

    st.dataframe(model_df, use_container_width=True)

    st.markdown("---")

    st.subheader("📊 Model Performance Comparison")

    fig = px.bar(
    model_df,
    x="Model",
    y="R² Score",
    color="Model",
    text_auto=".3f",
    title="R² Score Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
    model_df,
    x="Model",
    y="RMSE",
    color="Model",
    text_auto=".2f",
    title="RMSE Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
    model_df,
    x="Model",
    y="MAE",
    color="Model",
    text_auto=".2f",
    title="MAE Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

elif page == "⭐ Feature Importance":

    st.title("⭐ Feature Importance")
    st.markdown("Understand which features have the greatest impact on delivery time prediction.")

    feature_importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf_model.feature_importances_
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    fig = px.bar(
        feature_importance,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        text_auto=".3f",
        title="Random Forest Feature Importance"
    )

    fig.update_layout(
        yaxis=dict(categoryorder="total ascending")
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🏆 Top 10 Important Features")
    st.dataframe(feature_importance.head(10), use_container_width=True)

    
elif page == "🎯 Prediction":

    # ======================================================
    # PAGE HEADER
    # ======================================================

    st.markdown("""
    <div style="
        background: linear-gradient(90deg,#0B7A75,#0A6B67);
        padding:25px;
        border-radius:15px;
        color:white;
        text-align:center;
        margin-bottom:20px;
    ">
        <h1>🚚 Delivery Time Prediction</h1>
        <p style="font-size:18px;">
            Predict food delivery time using the trained Random Forest Model
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ======================================================
    # DELIVERY INFORMATION
    # ======================================================

    st.subheader("👤 Delivery Information")

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider(
            "Delivery Person Age",
            min_value=18,
            max_value=60,
            value=30
        )

        rating = st.slider(
            "Delivery Person Rating",
            min_value=1.0,
            max_value=5.0,
            value=4.5,
            step=0.1
        )

        vehicle_condition = st.selectbox(
            "Vehicle Condition",
            [0, 1, 2, 3]
        )

    with col2:

        multiple_deliveries = st.selectbox(
            "Multiple Deliveries",
            [0, 1, 2, 3]
        )

        prep_time = st.number_input(
            "Preparation Time (Minutes)",
            min_value=0,
            value=15
        )

        distance = st.number_input(
            "Distance (KM)",
            min_value=0.0,
            value=5.0,
            step=0.1
        )

    st.divider()

    # ======================================================
    # LOCATION DETAILS
    # ======================================================

    st.subheader("📍 Location Details")

    col1, col2 = st.columns(2)

    with col1:

        restaurant_lat = st.number_input(
            "Restaurant Latitude",
            value=22.745049,
            format="%.6f"
        )

        restaurant_long = st.number_input(
            "Restaurant Longitude",
            value=75.892471,
            format="%.6f"
        )

    with col2:

        delivery_lat = st.number_input(
            "Delivery Latitude",
            value=22.765049,
            format="%.6f"
        )

        delivery_long = st.number_input(
            "Delivery Longitude",
            value=75.912471,
            format="%.6f"
        )

    st.divider()

        # ======================================================
    # ENVIRONMENT DETAILS
    # ======================================================

    st.subheader("🌦 Environment Details")

    col1, col2 = st.columns(2)

    with col1:

        weather_map = {
        "Cloudy": 0,
        "Fog": 1,
        "Sandstorms": 3,
        "Stormy": 4,
        "Sunny": 5,
        "Windy": 6
        }
        weather = st.selectbox(
            "Weather Condition",
            list(weather_map.keys())
        )

        traffic_map = {
        "High": 0,
        "Jam": 1,
        "Low": 2,
        "Medium": 3
        }
        traffic = st.selectbox(
            "Road Traffic Density",
            list(traffic_map.keys())
        )

        city_map = {
        "Metropolitan": 0,
        "Semi-Urban": 2,
        "Urban": 3
        }
        city = st.selectbox(
            "City",
           list(city_map.keys())
        )

    with col2:

        order_type_map = {
        "Buffet": 0,
        "Drinks": 1,
        "Meal": 2,
        "Snack": 3
        }
        order_type = st.selectbox(
            "Order Type",
            list(order_type_map.keys())
        )

        vehicle_type_map = {
        "Bicycle": 0,
        "Electric Scooter": 1,
        "Motorcycle": 2,
        "Scooter": 3
        }
        vehicle_type = st.selectbox(
            "Vehicle Type",
            list(vehicle_type_map.keys())
        )

        festival_map = {
        "No": 1,
        "Yes": 2
        }
        festival = st.selectbox(
            "Festival",
            list(festival_map.keys()),
            
        )

    st.divider()

    # ======================================================
    # TIME DETAILS
    # ======================================================

    st.subheader("🕒 Time Details")

    col1, col2 = st.columns(2)

    with col1:

        order_hour = st.slider(
            "Order Hour",
            min_value=0,
            max_value=23,
            value=12
        )

        pickup_hour = st.slider(
            "Pickup Hour",
            min_value=0,
            max_value=23,
            value=12
        )

    with col2:

        weekday = st.selectbox(
            "Order Weekday",
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday"
            ]
        )

        weekday_mapping = {
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5,
            "Sunday": 6
        }

        weekday = weekday_mapping[weekday]

        weekend = st.radio(
            "Weekend",
            ["No", "Yes"],
            horizontal=True
        )

        weekend = 1 if weekend == "Yes" else 0

        peak_hour = st.radio(
            "Peak Hour",
            ["No", "Yes"],
            horizontal=True
        )

        peak_hour = 1 if peak_hour == "Yes" else 0

    st.divider()

    # ======================================================
    # PREDICT BUTTON
    # ======================================================

    predict = st.button(
        "🚀 Predict Delivery Time",
        use_container_width=True,
        type="primary"
    )

    if predict:

       
        # ==========================================
        # Create Input Dictionary
        # ==========================================

        input_dict = {

            "Delivery_person_Age": age,

            "Delivery_person_Ratings": rating,

            "Restaurant_latitude": restaurant_lat,

            "Restaurant_longitude": restaurant_long,

            "Delivery_location_latitude": delivery_lat,

            "Delivery_location_longitude": delivery_long,

            "Weatherconditions": weather_map[weather],
            "Road_traffic_density": traffic_map[traffic],
            "Vehicle_condition": vehicle_condition,
            "Type_of_order": order_type_map[order_type],
            "Type_of_vehicle": vehicle_type_map[vehicle_type],
            "multiple_deliveries": multiple_deliveries,
            "Festival": festival_map[festival],
            "City": city_map[city],

            "Order_Hour": order_hour,

            "Pickup_Hour": pickup_hour,

            "Prep_Time_min": prep_time,

            "Distance_km": distance,

            "Is_Weekend": weekend,

            "Order_Weekday": weekday,

            "Is_Peak_Hour": peak_hour

        }

        # ==========================================
        # Convert Dictionary to DataFrame
        # ==========================================

        input_data = pd.DataFrame([input_dict])


        input_data = input_data[feature_names]

        # ==========================================
        # Predict
        # ==========================================

        prediction = round(
            float(rf_model.predict(input_data)[0]),
            2
        )
            # ==========================================
        # Prediction Result
        # ==========================================

        st.markdown("---")

        st.markdown(f"""
        <div style="
            background:linear-gradient(135deg,#2563EB,#1E40AF);
            padding:30px;
            border-radius:18px;
            color:white;
            text-align:center;
            box-shadow:0px 6px 18px rgba(0,0,0,0.20);
        ">
            <h2>🎯 Estimated Delivery Time</h2>
            <h1 style="font-size:55px; margin-bottom:0;">
                {prediction} Minutes
            </h1>
            <p style="font-size:18px;">
                Prediction generated using Random Forest Model
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        # ==========================================
        # Quick Summary Cards
        # ==========================================

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "📍 Distance",
                f"{distance:.2f} KM"
            )

        with col2:
            st.metric(
                "🍔 Prep Time",
                f"{prep_time} Min"
            )

        with col3:
            st.metric(
                "⭐ Rating",
                f"{rating:.1f}"
            )

        with col4:
            st.metric(
                "🚚 Deliveries",
                multiple_deliveries
            )

        st.write("")

        # ==========================================
        # Delivery Status
        # ==========================================

        if prediction <= 25:

            st.success("✅ Fast Delivery Expected")

        elif prediction <= 40:

            st.warning("🟡 Moderate Delivery Time Expected")

        else:

            st.error("🔴 Delivery May Be Delayed")

        st.write("")

        # ==========================================
        # Prediction Summary
        # ==========================================

        st.subheader("📋 Prediction Summary")

        left, right = st.columns(2)

        with left:

            st.info(f"🌦️ Weather : **{weather}**")
            st.info(f"🚦 Traffic : **{traffic}**")
            st.info(f"🏙️ City : **{city}**")

        with right:

            st.info(f"🍽️ Order Type : **{order_type}**")
            st.info(f"🏍️ Vehicle : **{vehicle_type}**")
            st.info(f"🎉 Festival : **{festival}**")

        st.write("")

        summary = pd.DataFrame([{
            "Age": age,
            "Rating": rating,
            "Distance (KM)": distance,
            "Prep Time": prep_time,
            "Order Hour": order_hour,
            "Pickup Hour": pickup_hour,
            "Weekend": "Yes" if weekend else "No",
            "Peak Hour": "Yes" if peak_hour else "No"
        }])

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

elif page == "💡 Business Insights & Recommendation":

    st.title("📈 Business Insights & Recommendations")

    # ======================================
    # BUSINESS INSIGHTS
    # ======================================

    st.header("📊 Business Insights")

    with st.expander("🚦 Insight 1: Traffic Impact"):
        st.write("""
        Heavy traffic conditions result in the highest average delivery time,
        indicating that traffic congestion is the primary factor affecting delivery efficiency.
        """)

    with st.expander("🌦️ Insight 2: Weather Impact"):
        st.write("""
        Stormy and foggy weather conditions significantly increase delivery time
        compared to sunny weather.
        """)

    with st.expander("🏙️ Insight 3: City Analysis"):
        st.write("""
        Metropolitan cities receive the highest number of orders,
        requiring greater delivery capacity.
        """)

    with st.expander("🛵 Insight 4: Vehicle Analysis"):
        st.write("""
        Vehicle type influences delivery performance.
        Two-wheelers are generally more efficient in urban traffic.
        """)

    with st.expander("🎉 Insight 5: Festival Analysis"):
        st.write("""
        Delivery time increases during festivals due to higher demand
        and increased road congestion.
        """)

    # ======================================
    # BUSINESS RECOMMENDATIONS
    # ======================================

    st.header("💡 Business Recommendations")

    with st.expander("🚀 Recommendation 1: Optimize Delivery Routes"):
        st.write("""
        Use real-time traffic navigation and dynamic route optimization
        to reduce delivery delays.
        """)

    with st.expander("👨‍🍳 Recommendation 2: Increase Riders During Peak Hours"):
        st.write("""
        Deploy additional delivery partners during heavy traffic
        and festival periods.
        """)

    with st.expander("🛵 Recommendation 3: Improve Vehicle Allocation"):
        st.write("""
        Assign scooters or motorcycles for urban deliveries
        to improve delivery efficiency.
        """)

    with st.expander("🌦️ Recommendation 4: Weather-Based ETA"):
        st.write("""
        Use weather forecasts to provide more accurate
        estimated delivery times to customers.
        """)

    with st.expander("⭐ Recommendation 5: Monitor Delivery Performance"):
        st.write("""
        Track rider performance and reward high-performing
        delivery partners to improve service quality.
        """)