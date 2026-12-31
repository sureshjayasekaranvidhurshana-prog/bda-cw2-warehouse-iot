"""Phase 3.3 - GlobalMart warehouse dashboard.

Reads the Gold documents from Azure Cosmos DB. After teardown it falls back to
data/gold_export.csv, and the page always says which source is in use.
Run from the BDA CW folder: streamlit run phase3_serving/app.py
"""
import os

import altair as alt
import pandas as pd
import streamlit as st
from azure.core.exceptions import AzureError
from azure.cosmos import CosmosClient
from azure.cosmos.exceptions import CosmosHttpResponseError
from dotenv import load_dotenv

GOLD_CSV = "data/gold_export.csv"
BLUE = "#257de0"
COLUMNS = ["id", "product_id", "category", "primary_metric", "secondary_metric",
           "target_label", "at_risk_rate", "record_count"]


@st.cache_data(ttl=600, show_spinner="Reading Cosmos DB...")
def load_from_cosmos():
    """Read every product document. Cached for 10 minutes to avoid repeat RU costs."""
    client = CosmosClient(os.environ["COSMOS_ENDPOINT"], credential=os.environ["COSMOS_KEY"])
    container = client.get_database_client("globalmart").get_container_client("products")
    fields = ", ".join(f"c.{name}" for name in COLUMNS)
    rows = container.query_items(f"SELECT {fields} FROM c", enable_cross_partition_query=True)
    return pd.DataFrame(list(rows), columns=COLUMNS)


@st.cache_data
def load_from_csv():
    """Read the exported Gold table and rename it to the Cosmos DB field names."""
    df = pd.read_csv(GOLD_CSV).rename(columns={
        "avg_stock_level_units": "primary_metric",
        "avg_fulfillment_time_sec": "secondary_metric"})
    df["id"] = df["category"] + "_" + df["product_id"]
    df["target_label"] = (df["at_risk_rate"] >= 0.5).astype(int)
    return df[COLUMNS]


def load_data():
    """Return (data, source description)."""
    try:
        df = load_from_cosmos()
        if not df.empty:
            return df, "Azure Cosmos DB, cached for up to 10 minutes"
        reason = "the container is empty"
    except KeyError:
        reason = "the Cosmos DB settings are missing from .env"
    except (CosmosHttpResponseError, AzureError):
        reason = "Cosmos DB could not be reached"
    return load_from_csv(), f"exported Gold file, because {reason}"


load_dotenv()
st.set_page_config(page_title="GlobalMart warehouses", layout="wide")
st.title("GlobalMart warehouse stock dashboard")

data, source = load_data()
st.caption(f"Source: {source}. Each row is one product in one warehouse, "
           "averaged over its Kaggle records.")

warehouses = sorted(data["category"].unique())
chosen = st.multiselect("Warehouse", warehouses, default=warehouses)
view = data[data["category"].isin(chosen)]
if view.empty:
    st.info("Choose at least one warehouse.")
    st.stop()

one, two, three = st.columns(3)
one.metric("Product locations", f"{len(view):,}")
two.metric("Average stock", f"{view['primary_metric'].mean():.1f} units")
three.metric("Average fulfilment time", f"{view['secondary_metric'].mean():.1f} s")

st.subheader("Distribution of average order fulfilment time")
histogram = alt.Chart(view).mark_bar(
    color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, binSpacing=2
).encode(
    x=alt.X("secondary_metric:Q", bin=alt.Bin(maxbins=20),
            title="Average fulfilment time (seconds)"),
    y=alt.Y("count():Q", title="Number of product locations"),
    tooltip=[alt.Tooltip("secondary_metric:Q", bin=alt.Bin(maxbins=20), title="Seconds"),
             alt.Tooltip("count():Q", title="Product locations")],
).properties(height=300)
st.altair_chart(histogram, width="stretch")

st.subheader("10 lowest-stock product locations")
lowest = view.nsmallest(10, ["primary_metric", "secondary_metric"]).copy()
lowest["location"] = lowest["product_id"] + " in " + lowest["category"]
base = alt.Chart(lowest).encode(
    x=alt.X("primary_metric:Q", title="Average Current_Stock_Level (units)"),
    y=alt.Y("location:N", sort=lowest["location"].tolist(), title=None),
    tooltip=[alt.Tooltip("location:N", title="Location"),
             alt.Tooltip("primary_metric:Q", title="Average stock (units)", format=".2f")])
bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, height=18)
labels = base.mark_text(align="left", dx=5, color="#808080").encode(text=alt.Text("primary_metric:Q", format=".1f"))
st.altair_chart((bars + labels).properties(height=320), width="stretch")

lowest["at_risk_rate"] = lowest["at_risk_rate"] * 100
st.dataframe(
    lowest[["product_id", "category", "primary_metric", "secondary_metric",
            "at_risk_rate", "record_count"]],
    hide_index=True, width="stretch",
    column_config={
        "product_id": "Product",
        "category": "Warehouse",
        "primary_metric": st.column_config.NumberColumn("Average stock (units)", format="%.2f"),
        "secondary_metric": st.column_config.NumberColumn("Average fulfilment (seconds)", format="%.2f"),
        "at_risk_rate": st.column_config.NumberColumn("At-risk records (%)", format="%.1f"),
        "record_count": "Source records"})
