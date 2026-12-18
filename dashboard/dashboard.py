from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

# ----------------------------------------------------------------------------
# Konfigurasi halaman dan gaya visual (konsisten dengan notebook)
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Dashboard E-Commerce", page_icon="🛒", layout="wide")

PRIMARY = "#1F6F8B"   # sorotan / hal positif
ACCENT = "#D1495B"    # peringatan / masalah
GOLD = "#E9A23B"
MUTED = "#C9D1D9"
TEXT = "#2B2F36"

sns.set_theme(style="white")
plt.rcParams.update({
    "axes.edgecolor": "#9AA4AF", "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left",
})

DATA_PATH = Path(__file__).parent / "main_data.csv"
DELAY_LABELS = ["Tepat waktu / lebih cepat", "Telat 1-3 hari", "Telat 4-7 hari", "Telat > 7 hari"]


def juta(x, _=None):
    return f"R$ {x / 1e6:.1f} jt"


def juta2(x):
    return f"R$ {x / 1e6:.2f} jt"


def rapikan(ax, grid_axis="y"):
    sns.despine(ax=ax)
    ax.grid(axis=grid_axis, color="#E6EAEE", linewidth=0.8)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat data...")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"],
    )
    df["purchase_date"] = df["order_purchase_timestamp"].dt.normalize()
    df["purchase_month"] = df["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    return df


def add_delay_group(order_df: pd.DataFrame) -> pd.DataFrame:
    order_df = order_df.copy()
    order_df["delay_group"] = pd.cut(
        order_df["delay_days"], bins=[-np.inf, 0, 3, 7, np.inf], labels=DELAY_LABELS
    )
    return order_df


def compute_rfm(df: pd.DataFrame):
    snapshot = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
    rfm = (df.groupby("customer_unique_id")
             .agg(last_purchase=("order_purchase_timestamp", "max"),
                  frequency=("order_id", "nunique"),
                  monetary=("price", "sum"))
             .reset_index())
    rfm["recency"] = (snapshot - rfm["last_purchase"]).dt.days
    try:
        rfm["r_score"] = pd.qcut(rfm["recency"], 4, labels=[4, 3, 2, 1]).astype(int)
    except ValueError:  # terlalu banyak nilai kembar pada data yang sangat kecil
        rfm["r_score"] = pd.qcut(rfm["recency"].rank(method="first"), 4, labels=[4, 3, 2, 1]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)

    kondisi = [
        rfm["frequency"] >= 2,
        (rfm["r_score"] >= 3) & (rfm["m_score"] >= 3),
        (rfm["r_score"] <= 2) & (rfm["m_score"] >= 3),
        rfm["r_score"] >= 3,
    ]
    nama = ["Loyal Repeat Buyers", "Recent Big Spenders", "Lapsed Big Spenders", "Recent Small Spenders"]
    rfm["segment"] = np.select(kondisi, nama, default="Lapsed Small Spenders")

    seg = (rfm.groupby("segment")
              .agg(customers=("customer_unique_id", "count"), revenue=("monetary", "sum"),
                   avg_recency=("recency", "mean"), avg_frequency=("frequency", "mean"),
                   avg_monetary=("monetary", "mean"))
              .reset_index())
    seg["customers_pct"] = seg["customers"] / seg["customers"].sum() * 100
    seg["revenue_pct"] = seg["revenue"] / seg["revenue"].sum() * 100
    return seg, snapshot


# ----------------------------------------------------------------------------
# Sidebar: filter
# ----------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(f"Berkas data tidak ditemukan: {DATA_PATH}")
    st.stop()

data = load_data()

with st.sidebar:
    st.title("🛒 E-Commerce Dashboard")
    st.caption("Olist E-Commerce Public Dataset (pesanan *delivered*, Jan 2017 - Agu 2018)")
    st.header("Filter")

    min_date = data["purchase_date"].min().date()
    max_date = data["purchase_date"].max().date()
    rentang = st.date_input("Rentang tanggal pembelian", value=(min_date, max_date),
                            min_value=min_date, max_value=max_date)

    semua_state = sorted(data["customer_state"].unique())
    state_dipilih = st.multiselect("Negara bagian pelanggan", options=semua_state, default=semua_state,
                                   help="Kosongkan atau pilih sebagian untuk memfokuskan analisis.")

    min_orders = st.slider("Minimal pesanan per negara bagian (grafik keterlambatan)", 0, 500, 100, step=10,
                           help="Negara bagian dengan pesanan sedikit membuat persentase tidak stabil.")

if not isinstance(rentang, (tuple, list)) or len(rentang) != 2:
    st.info("Pilih tanggal mulai dan tanggal akhir pada filter di sisi kiri.")
    st.stop()

tgl_awal, tgl_akhir = pd.Timestamp(rentang[0]), pd.Timestamp(rentang[1])
if not state_dipilih:
    state_dipilih = semua_state

df = data[data["purchase_date"].between(tgl_awal, tgl_akhir) & data["customer_state"].isin(state_dipilih)]
if df.empty:
    st.warning("Tidak ada data untuk filter yang dipilih. Ubah rentang tanggal atau negara bagian.")
    st.stop()

order_df = add_delay_group(df.drop_duplicates(subset="order_id"))

# ----------------------------------------------------------------------------
# Header dan KPI
# ----------------------------------------------------------------------------
st.title("Dashboard Analisis E-Commerce")
st.caption(f"Periode {tgl_awal:%d %b %Y} - {tgl_akhir:%d %b %Y} | {len(state_dipilih)} negara bagian")

total_revenue = df["price"].sum()
total_orders = order_df["order_id"].nunique()
avg_review = order_df["review_score"].mean()
late_pct_nasional = order_df["is_late"].mean() * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total revenue", juta2(total_revenue))
k2.metric("Total pesanan", f"{total_orders:,}")
k3.metric("Rata-rata review", f"{avg_review:.2f} / 5" if pd.notna(avg_review) else "-")
k4.metric("Pesanan terlambat", f"{late_pct_nasional:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Revenue & Kategori (Pertanyaan 1)",
    "🚚 Pengiriman & Review (Pertanyaan 2)",
    "👥 Segmentasi RFM",
    "🗺️ Geospasial",
])

# ----------------------------------------------------------------------------
# Tab 1: revenue bulanan dan kategori
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Kategori apa yang menyumbang revenue terbesar dan bagaimana tren bulanannya?")

    monthly = (df.groupby("purchase_month")
                 .agg(revenue=("price", "sum"), orders=("order_id", "nunique")).reset_index())
    monthly["mom_growth_pct"] = monthly["revenue"].pct_change() * 100

    col_a, col_b = st.columns([1.15, 1])

    with col_a:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.plot(monthly["purchase_month"], monthly["revenue"], color=PRIMARY, linewidth=2.5, marker="o", markersize=5)
        peak = monthly.loc[monthly["revenue"].idxmax()]
        ax.scatter(peak["purchase_month"], peak["revenue"], color=ACCENT, s=80, zorder=5)
        ax.annotate(f"Puncak: {peak['purchase_month']:%b %Y}\n{juta2(peak['revenue'])}",
                    xy=(peak["purchase_month"], peak["revenue"]), xytext=(0, 14), textcoords="offset points",
                    ha="center", color=ACCENT, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, monthly["revenue"].max() * 1.25)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(juta))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        ax.set_xlabel("")
        ax.set_ylabel("Revenue per bulan")
        ax.set_title("Tren revenue bulanan", pad=12)
        rapikan(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        category = (df[df["product_category"] != "unknown"]
                    .groupby("product_category").agg(revenue=("price", "sum")).sort_values("revenue", ascending=False)
                    .reset_index())
        category["share_pct"] = category["revenue"] / category["revenue"].sum() * 100
        top10 = category.head(10).sort_values("revenue")
        warna = [PRIMARY if i >= len(top10) - 3 else MUTED for i in range(len(top10))]

        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.barh(top10["product_category"].str.replace("_", " "), top10["revenue"], color=warna, height=0.68)
        for y, (rev, share) in enumerate(zip(top10["revenue"], top10["share_pct"])):
            ax.text(rev + top10["revenue"].max() * 0.01, y, f"{juta2(rev)} ({share:.1f}%)", va="center", fontsize=8.5, color=TEXT)
        ax.set_xlim(0, top10["revenue"].max() * 1.45)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(juta))
        ax.set_xlabel("Total revenue")
        ax.set_ylabel("")
        ax.set_title(f"10 kategori teratas ({category['share_pct'].head(10).sum():.0f}% revenue)", pad=12)
        rapikan(ax, grid_axis="x")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if len(category):
        t = category.iloc[0]
        st.info(
            f"**Insight:** kategori dengan revenue terbesar pada filter ini adalah **{t['product_category'].replace('_', ' ')}** "
            f"({juta2(t['revenue'])}, {t['share_pct']:.1f}% revenue). Bulan dengan revenue tertinggi adalah "
            f"**{peak['purchase_month']:%B %Y}** ({juta2(peak['revenue'])})."
        )
    with st.expander("Lihat data revenue bulanan"):
        tampil = monthly.copy()
        tampil["purchase_month"] = tampil["purchase_month"].dt.strftime("%Y-%m")
        st.dataframe(tampil.rename(columns={"purchase_month": "bulan", "mom_growth_pct": "pertumbuhan_mom_%"}).round(1),
                     hide_index=True)

# ----------------------------------------------------------------------------
# Tab 2: pengiriman dan review
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Seberapa besar keterlambatan pengiriman per negara bagian dan dampaknya pada review?")

    state = (order_df.groupby("customer_state")
             .agg(orders=("order_id", "count"), late_pct=("is_late", lambda s: s.mean() * 100),
                  avg_review=("review_score", "mean"))
             .reset_index())
    state = state[state["orders"] >= min_orders].sort_values("late_pct", ascending=False)

    col_a, col_b = st.columns(2)
    with col_a:
        top_late = state.head(10).sort_values("late_pct")
        if top_late.empty:
            st.warning("Tidak ada negara bagian yang memenuhi batas minimal pesanan. Turunkan batas pada filter.")
        else:
            warna = [ACCENT if i >= len(top_late) - 3 else MUTED for i in range(len(top_late))]
            etiket = [f"{s} (n = {n:,})" for s, n in zip(top_late["customer_state"], top_late["orders"])]
            fig, ax = plt.subplots(figsize=(7, 4.8))
            ax.barh(etiket, top_late["late_pct"], color=warna, height=0.68)
            for y, v in enumerate(top_late["late_pct"]):
                ax.text(v + top_late["late_pct"].max() * 0.01, y, f"{v:.1f}%", va="center", fontsize=9, color=TEXT)
            ax.axvline(late_pct_nasional, color=PRIMARY, linestyle="--", linewidth=1.5)
            ax.set_ylim(-1.2, len(top_late) - 0.4)
            ax.text(late_pct_nasional + top_late["late_pct"].max() * 0.01, -0.85,
                    f"Rata-rata filter {late_pct_nasional:.1f}%", color=PRIMARY, fontsize=9, fontweight="bold")
            ax.set_xlim(0, max(top_late["late_pct"].max(), late_pct_nasional) * 1.15)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
            ax.set_xlabel("Pesanan terlambat dari estimasi")
            ax.set_ylabel("")
            ax.set_title("Negara bagian dengan keterlambatan tertinggi", pad=12)
            rapikan(ax, grid_axis="x")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with col_b:
        delay_review = (order_df.groupby("delay_group", observed=True)
                        .agg(orders=("order_id", "count"), avg_review=("review_score", "mean"),
                             bad_pct=("review_score", lambda s: (s.dropna() <= 2).mean() * 100))
                        .reindex(DELAY_LABELS).dropna(subset=["orders"]).reset_index())
        palet = dict(zip(DELAY_LABELS, [PRIMARY, GOLD, ACCENT, ACCENT]))
        fig, ax = plt.subplots(figsize=(7, 4.8))
        bars = ax.bar(delay_review["delay_group"].astype(str), delay_review["avg_review"],
                      color=[palet[str(g)] for g in delay_review["delay_group"]], width=0.62)
        for b, v, n in zip(bars, delay_review["avg_review"], delay_review["orders"]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.2f}", ha="center", fontsize=10.5, fontweight="bold", color=TEXT)
            ax.text(b.get_x() + b.get_width() / 2, 0.12, f"n = {int(n):,}", ha="center", fontsize=8.5, color="white")
        ax.set_ylim(0, 5.3)
        ax.set_xlabel("")
        ax.set_ylabel("Rata-rata review score")
        ax.set_title("Semakin telat, semakin rendah review", pad=12)
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        rapikan(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if len(delay_review) >= 2:
        tepat = delay_review.iloc[0]["avg_review"]
        terparah = delay_review.iloc[-1]
        st.info(
            f"**Insight:** pesanan tepat waktu memperoleh review rata-rata **{tepat:.2f}**, sedangkan kelompok "
            f"**{terparah['delay_group']}** hanya **{terparah['avg_review']:.2f}** "
            f"({terparah['bad_pct']:.0f}% review bernilai 1-2)."
        )
    with st.expander("Lihat data per negara bagian"):
        st.dataframe(state.rename(columns={"customer_state": "negara_bagian", "late_pct": "terlambat_%"}).round(2),
                     hide_index=True)

# ----------------------------------------------------------------------------
# Tab 3: RFM
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Segmentasi pelanggan dengan RFM Analysis")
    st.caption("Recency = hari sejak pembelian terakhir (acuan: sehari setelah transaksi terakhir pada filter), "
               "Frequency = jumlah pesanan unik, Monetary = total belanja. Pelanggan dengan F >= 2 menjadi "
               "*Loyal Repeat Buyers*; sisanya dibagi menurut kuartil Recency dan Monetary.")

    if df["customer_unique_id"].nunique() < 8:
        st.warning("Jumlah pelanggan pada filter terlalu sedikit untuk segmentasi RFM.")
    else:
        seg, snapshot = compute_rfm(df)
        urutan = ["Recent Big Spenders", "Lapsed Big Spenders", "Loyal Repeat Buyers",
                  "Recent Small Spenders", "Lapsed Small Spenders"]
        warna_segmen = {"Recent Big Spenders": PRIMARY, "Lapsed Big Spenders": ACCENT, "Loyal Repeat Buyers": GOLD,
                        "Recent Small Spenders": MUTED, "Lapsed Small Spenders": MUTED}
        seg = seg.set_index("segment").reindex(urutan[::-1]).dropna(subset=["customers"]).reset_index()

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
        for ax, kolom, judul in [(axes[0], "customers_pct", "Porsi jumlah pelanggan"), (axes[1], "revenue_pct", "Porsi revenue")]:
            ax.barh(seg["segment"], seg[kolom], color=[warna_segmen[s] for s in seg["segment"]], height=0.65)
            for y, v in enumerate(seg[kolom]):
                ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=10, color=TEXT)
            ax.set_xlim(0, max(seg[kolom].max() * 1.2, 10))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
            ax.set_title(judul, pad=10)
            ax.set_xlabel("")
            ax.set_ylabel("")
            rapikan(ax, grid_axis="x")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        ulang = (df.groupby("customer_unique_id")["order_id"].nunique() >= 2).mean() * 100
        big = seg[seg["segment"].str.contains("Big")]
        st.info(
            f"**Insight:** hanya **{ulang:.1f}%** pelanggan yang membeli lebih dari satu kali. Segmen *Big Spenders* "
            f"({big['customers_pct'].sum():.0f}% pelanggan) menyumbang **{big['revenue_pct'].sum():.0f}%** revenue. "
            f"Tanggal acuan RFM: {snapshot:%d %b %Y}."
        )
        tampil = seg.set_index("segment").loc[[s for s in urutan if s in set(seg["segment"])]].reset_index()
        st.dataframe(tampil.rename(columns={
            "segment": "segmen", "customers": "pelanggan", "revenue": "revenue (R$)", "avg_recency": "rata2 recency (hari)",
            "avg_frequency": "rata2 frekuensi", "avg_monetary": "rata2 monetary (R$)",
            "customers_pct": "% pelanggan", "revenue_pct": "% revenue"}).round(1), hide_index=True)

# ----------------------------------------------------------------------------
# Tab 4: geospasial
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Sebaran pelanggan dan revenue")
    geo = (df.dropna(subset=["lat", "lng"])
             .groupby(["zip_prefix", "lat", "lng"])
             .agg(orders=("order_id", "nunique"), revenue=("price", "sum"))
             .reset_index()
             .sort_values("revenue"))

    col_a, col_b = st.columns([1.5, 1])
    with col_a:
        if geo.empty:
            st.warning("Tidak ada titik koordinat pada filter ini.")
        else:
            map_fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
            kwargs = {"map_style": "carto-positron"} if hasattr(px, "scatter_map") else {"mapbox_style": "carto-positron"}
            fig = map_fn(geo, lat="lat", lon="lng", size="orders", color="revenue", size_max=18, zoom=3,
                         center={"lat": -15.0, "lon": -50.0}, color_continuous_scale="YlGnBu",
                         hover_data={"orders": True, "revenue": ":,.0f", "lat": False, "lng": False},
                         labels={"orders": "Pesanan", "revenue": "Revenue (R$)"}, height=520, **kwargs)
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig)
            st.caption("Ukuran titik = jumlah pesanan; warna = revenue per kode pos. Peta menggunakan koordinat rata-rata kode pos pelanggan.")

    with col_b:
        state_rev = (df.groupby("customer_state").agg(revenue=("price", "sum")).sort_values("revenue", ascending=False).reset_index())
        state_rev["share_pct"] = state_rev["revenue"] / state_rev["revenue"].sum() * 100
        top6 = state_rev.head(6).sort_values("revenue")
        fig, ax = plt.subplots(figsize=(5.5, 4.6))
        ax.barh(top6["customer_state"], top6["share_pct"],
                color=[PRIMARY if s == state_rev.iloc[0]["customer_state"] else MUTED for s in top6["customer_state"]], height=0.65)
        for y, v in enumerate(top6["share_pct"]):
            ax.text(v + top6["share_pct"].max() * 0.015, y, f"{v:.1f}%", va="center", fontsize=10, color=TEXT)
        ax.set_xlim(0, top6["share_pct"].max() * 1.2)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
        ax.set_xlabel("Pangsa revenue")
        ax.set_ylabel("")
        ax.set_title("Pangsa revenue per negara bagian", pad=12)
        rapikan(ax, grid_axis="x")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        f"**Insight:** negara bagian terbesar, **{state_rev.iloc[0]['customer_state']}**, menyumbang "
        f"**{state_rev.iloc[0]['share_pct']:.1f}%** revenue pada filter ini; tiga teratas bersama-sama "
        f"{state_rev['share_pct'].head(3).sum():.0f}%."
    )

st.caption("© Proyek Analisis Data - Dicoding | Sumber data: Olist Brazilian E-Commerce Public Dataset")
