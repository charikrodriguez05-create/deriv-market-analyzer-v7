import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from assistant_engine import explain_market_state
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from io import BytesIO
from datetime import date, datetime
from pathlib import Path

st.set_page_config(
    page_title="Deriv Market Analyzer",
    page_icon="📊",
    layout="wide"
)

# Identidad visual: panel oscuro, acentos turquesa y tarjetas limpias.
st.markdown("""
<style>
:root {
    --dma-bg: #0b1220;
    --dma-panel: #121c2d;
    --dma-panel-2: #172438;
    --dma-border: rgba(148, 163, 184, .18);
    --dma-text: #e8eef7;
    --dma-muted: #9aabc0;
    --dma-accent: #38d6c5;
}
.stApp { background: radial-gradient(circle at 80% 0%, #172b43 0%, #0b1220 42%); color: var(--dma-text); }
[data-testid="stHeader"] { background: rgba(11,18,32,.82); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #101b2c 0%, #0d1625 100%); border-right: 1px solid var(--dma-border); }
[data-testid="stSidebar"] * { color: var(--dma-text); }
.block-container { padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1500px; }
.dma-hero { padding: 1.35rem 1.55rem; margin-bottom: 1.2rem; border: 1px solid var(--dma-border); border-radius: 18px; background: linear-gradient(115deg, rgba(24,45,67,.96), rgba(16,29,47,.92)); box-shadow: 0 14px 40px rgba(0,0,0,.18); }
.dma-kicker { color: var(--dma-accent); text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 800; margin-bottom: .35rem; }
.dma-title { color: #f4f8ff; font-size: clamp(1.8rem, 3vw, 2.55rem); line-height: 1.1; font-weight: 800; margin: 0; }
.dma-subtitle { color: #b3c2d5; margin: .55rem 0 0 0; font-size: .96rem; }
[data-testid="stMetric"] { background: linear-gradient(145deg, rgba(23,36,56,.96), rgba(17,28,44,.96)); border: 1px solid var(--dma-border); padding: 1rem 1.1rem; border-radius: 14px; box-shadow: 0 8px 24px rgba(0,0,0,.12); }
[data-testid="stMetricLabel"] { color: #aebed1; }
[data-testid="stMetricValue"] { color: #f3f8ff; }
.stTabs [data-baseweb="tab-list"] { gap: .45rem; border-bottom: 1px solid var(--dma-border); }
.stTabs [data-baseweb="tab"] { background: rgba(23,36,56,.72); border: 1px solid transparent; border-radius: 10px 10px 0 0; padding: .65rem 1rem; }
.stTabs [aria-selected="true"] { border-color: var(--dma-border); color: var(--dma-accent) !important; background: #172438; }
.stButton button, .stDownloadButton button { border-radius: 10px; border: 1px solid rgba(56,214,197,.45); background: linear-gradient(100deg, #167f80, #176c86); color: white; font-weight: 700; }
.stButton button:hover, .stDownloadButton button:hover { border-color: var(--dma-accent); color: white; }
[data-testid="stDataFrame"] { border: 1px solid var(--dma-border); border-radius: 12px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 12px; }
h1, h2, h3 { letter-spacing: -.025em; }
hr { border-color: var(--dma-border); }
small, .stCaption { color: var(--dma-muted); }
</style>
""", unsafe_allow_html=True)

ASSETS = {
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "Google (GOOGL)": "GOOGL",
    "Amazon (AMZN)": "AMZN",
    "NVIDIA (NVDA)": "NVDA",
}

PERIODS = {
    "1 mes": "1mo",
    "3 meses": "3mo",
    "6 meses": "6mo",
    "1 año": "1y",
    "2 años": "2y",
}

# ==========================================
# HISTORIAL PERMANENTE DE ANALISIS
# ==========================================

HISTORY_FILE = Path(__file__).parent / "historial_analisis.csv"


def save_analysis_history(dashboard, period_label):
    """Guarda una copia de los resultados de cada análisis."""
    history = dashboard.copy()
    history["Fecha de análisis"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history["Periodo analizado"] = period_label

    if HISTORY_FILE.exists():
        previous = pd.read_csv(HISTORY_FILE)
        history = pd.concat([previous, history], ignore_index=True)

    history.to_csv(HISTORY_FILE, index=False, encoding="utf-8-sig")


def load_analysis_history():
    """Carga el historial guardado."""
    if HISTORY_FILE.exists():
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame()


@st.cache_data(ttl=900)
def download_data(ticker: str, period: str) -> pd.DataFrame:
    data = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.copy()
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data = data.dropna(subset=["Close"])

    close = data["Close"]
    data["SMA_5"] = close.rolling(5).mean()
    data["SMA_10"] = close.rolling(10).mean()

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.rolling(14).mean()
    avg_loss = losses.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))

    # Si el promedio de pérdidas es cero y hay ganancias, RSI = 100.
    data.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100
    # Si no hay ganancias ni pérdidas, se asigna un RSI neutral.
    data.loc[(avg_loss == 0) & (avg_gain == 0), "RSI"] = 50

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["Histogram"] = data["MACD"] - data["Signal"]

    return data


def create_dashboard_pdf(dashboard: pd.DataFrame, period_label: str) -> bytes:
    """Genera un informe PDF descargable del resumen general."""
    buffer = BytesIO()

    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.suptitle(
            "DERIV MARKET ANALYZER · Informe de mercado",
            fontsize=18,
            fontweight="bold",
            y=0.96
        )
        fig.text(
            0.08,
            0.90,
            f"Periodo analizado: {period_label}   |   Fecha de generación: {date.today().isoformat()}",
            fontsize=10
        )
        fig.text(0.08, 0.84, f"Activos incluidos: {len(dashboard)}", fontsize=11)

        ax = fig.add_axes([0.06, 0.12, 0.88, 0.64])
        ax.axis("off")
        table_data = dashboard.copy()

        for col in ["Último cierre", "Variación del periodo (%)", "RSI", "MACD"]:
            if col in table_data:
                table_data[col] = table_data[col].map(
                    lambda x: f"{x:.2f}" if pd.notna(x) else "N/D"
                )

        table = ax.table(
            cellText=table_data.values,
            colLabels=table_data.columns,
            loc="center",
            cellLoc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.8)

        fig.text(
            0.08,
            0.06,
            "Informe educativo basado en datos históricos. No es una predicción ni una recomendación de inversión.",
            fontsize=8
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        colors = [
            "#159b85" if x >= 0 else "#d65b68"
            for x in dashboard["Variación del periodo (%)"]
        ]
        ax.bar(
            dashboard["Activo"],
            dashboard["Variación del periodo (%)"],
            color=colors
        )
        ax.axhline(0, color="gray", linewidth=.8)
        ax.set_title("Variación histórica por activo (%)")
        ax.set_ylabel("Variación (%)")
        ax.grid(axis="y", alpha=.25)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    buffer.seek(0)
    return buffer.getvalue()


def create_simulation_pdf(ticker: str, simulation: dict) -> bytes:
    """Genera un informe PDF de la simulación retrospectiva educativa."""
    buffer = BytesIO()

    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.suptitle(
            f"Informe de simulación educativa · {ticker}",
            fontsize=18,
            fontweight="bold",
            y=0.95
        )

        lines = [
            f"Variación histórica del activo: {simulation['market_return']:.2f}%",
            f"Simulación SMA 5/10: {simulation['strategy_return']:.2f}%",
            f"Tiempo expuesto: {simulation['exposure']:.1f}%",
            f"Operaciones cerradas: {simulation['trade_count']}",
            f"Porcentaje de aciertos: {simulation['win_rate']:.1f}%",
            f"Máxima caída (drawdown): {simulation['max_drawdown']:.2f}%",
            "",
            "Simulación retrospectiva simplificada. No incluye comisiones, deslizamiento ni impuestos.",
            "No representa resultados futuros ni constituye una recomendación de inversión."
        ]

        fig.text(0.10, 0.82, "\n".join(lines), fontsize=13, va="top", linespacing=1.8)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        series = simulation["series"]
        equity = (1 + series["Strategy_Return"]).cumprod()
        benchmark = (1 + series["Market_Return"]).cumprod()

        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.plot(equity.index, equity, label="Simulación SMA 5/10")
        ax.plot(benchmark.index, benchmark, label="Activo de referencia")
        ax.set_title("Crecimiento hipotético de 1 unidad")
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        trades = simulation.get("trades", pd.DataFrame())

        if not trades.empty:
            fig = plt.figure(figsize=(11.7, 8.3))
            ax = fig.add_axes([0.04, 0.12, 0.92, 0.76])
            ax.axis("off")
            ax.set_title("Registro de operaciones simuladas", pad=18)

            table = ax.table(
                cellText=trades.round(3).values,
                colLabels=trades.columns,
                loc="center",
                cellLoc="center"
            )
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            table.scale(1, 1.5)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    buffer.seek(0)
    return buffer.getvalue()


def backtest_educational(data: pd.DataFrame) -> dict:
    """Simulación histórica ilustrativa; no ejecuta operaciones reales."""
    frame = data.dropna(subset=["SMA_5", "SMA_10"]).copy()

    if len(frame) < 3:
        return {"message": "No hay suficientes datos para simular."}

    # La posición se desplaza un día para evitar usar información futura.
    frame["Position"] = (
        (frame["SMA_5"] > frame["SMA_10"]).astype(int).shift(1).fillna(0)
    )
    frame["Market_Return"] = frame["Close"].pct_change().fillna(0)
    frame["Strategy_Return"] = frame["Position"] * frame["Market_Return"]

    market_growth = (1 + frame["Market_Return"]).prod() - 1
    strategy_growth = (1 + frame["Strategy_Return"]).prod() - 1
    exposure = frame["Position"].mean() * 100

    equity = (1 + frame["Strategy_Return"]).cumprod()
    drawdown = (equity / equity.cummax()) - 1

    trades = []
    active = frame["Position"].to_numpy(dtype=int)
    i = 0

    while i < len(frame):
        if active[i] == 0:
            i += 1
            continue

        start_i = i

        while i + 1 < len(frame) and active[i + 1] == 1:
            i += 1

        end_i = i

        entry_price = (
            float(frame["Close"].iloc[start_i - 1])
            if start_i > 0
            else float(frame["Close"].iloc[start_i])
        )
        exit_price = float(frame["Close"].iloc[end_i])

        trade_return = float(
            (1 + frame["Market_Return"].iloc[start_i:end_i + 1]).prod() - 1
        )
        is_open = end_i == len(frame) - 1

        trades.append({
            "Entrada": frame.index[start_i].strftime("%Y-%m-%d"),
            "Salida / valoración": frame.index[end_i].strftime("%Y-%m-%d"),
            "Precio de entrada (aprox.)": entry_price,
            "Precio de salida / valoración": exit_price,
            "Rendimiento (%)": trade_return * 100,
            "Resultado": (
                "Positiva" if trade_return > 0
                else ("Negativa" if trade_return < 0 else "Neutra")
            ),
            "Estado": (
                "Abierta al cierre del periodo" if is_open else "Cerrada"
            )
        })

        i += 1

    trades_df = pd.DataFrame(trades)
    closed_trades = (
        trades_df[trades_df["Estado"] == "Cerrada"]
        if not trades_df.empty
        else trades_df
    )

    wins = (
        int((closed_trades["Rendimiento (%)"] > 0).sum())
        if not closed_trades.empty else 0
    )
    losses = (
        int((closed_trades["Rendimiento (%)"] < 0).sum())
        if not closed_trades.empty else 0
    )
    closed_count = len(closed_trades)
    win_rate = (wins / closed_count * 100) if closed_count else 0.0

    return {
        "market_return": market_growth * 100,
        "strategy_return": strategy_growth * 100,
        "exposure": exposure,
        "max_drawdown": float(drawdown.min() * 100),
        "trade_count": closed_count,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "trades": trades_df,
        "series": frame
    }


st.markdown("""
<div class="dma-hero">
  <div class="dma-kicker">Market intelligence · Educational dashboard</div>
  <div class="dma-title">DERIV MARKET ANALYZER</div>
  <p class="dma-subtitle">Análisis histórico, indicadores técnicos y simulación de estrategias en un solo panel.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Configuración")
    selected_assets = st.multiselect(
        "Activos",
        options=list(ASSETS.keys()),
        default=list(ASSETS.keys())
    )
    period_label = st.selectbox("Periodo", list(PERIODS.keys()), index=1)
    period = PERIODS[period_label]
    st.caption(
        "Los datos se consultan desde Yahoo Finance. "
        "Puede haber retrasos o diferencias frente a otras plataformas."
    )

tab0, tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Dashboard",
    "📈 Análisis",
    "⚖️ Comparación",
    "🧪 Simulador",
    "📚 Historial"
])

if not selected_assets:
    st.info("Selecciona al menos un activo en el panel lateral.")
else:
    results = {}

    with st.spinner("Consultando datos históricos..."):
        for asset_name in selected_assets:
            ticker = ASSETS[asset_name]
            results[ticker] = download_data(ticker, period)

    valid = {k: v for k, v in results.items() if not v.empty}

    if not valid:
        st.error("No se pudieron obtener datos. Intenta de nuevo más tarde.")
    else:
        with tab0:
            st.subheader("🏠 Resumen general del mercado")
            st.caption(
                f"Vista conjunta de {len(valid)} activos · "
                f"Periodo seleccionado: {period_label}"
            )

            dashboard_rows = []

            for ticker, asset_df in valid.items():
                latest = asset_df.iloc[-1]
                first_close = float(asset_df["Close"].dropna().iloc[0])
                last_close = float(latest["Close"])
                change = (
                    ((last_close / first_close) - 1) * 100
                    if first_close else np.nan
                )

                sma5, sma10 = latest["SMA_5"], latest["SMA_10"]

                if pd.isna(sma5) or pd.isna(sma10):
                    trend = "Datos insuficientes"
                elif sma5 > sma10:
                    trend = "SMA 5 sobre SMA 10"
                elif sma5 < sma10:
                    trend = "SMA 5 bajo SMA 10"
                else:
                    trend = "Medias iguales"

                rsi = latest["RSI"]

                if pd.isna(rsi):
                    rsi_state = "N/D"
                elif rsi >= 70:
                    rsi_state = "Zona alta (≥70)"
                elif rsi <= 30:
                    rsi_state = "Zona baja (≤30)"
                else:
                    rsi_state = "Zona intermedia"

                dashboard_rows.append({
                    "Activo": ticker,
                    "Último cierre": last_close,
                    "Variación del periodo (%)": change,
                    "RSI": rsi,
                    "MACD": latest["MACD"],
                    "Lectura SMA": trend,
                    "Lectura RSI": rsi_state,
                    "Fecha de datos": asset_df.index[-1].strftime("%Y-%m-%d")
                })

            dashboard = pd.DataFrame(dashboard_rows).sort_values(
                "Variación del periodo (%)",
                ascending=False
            )

            best = dashboard.iloc[0]
            avg_change = dashboard["Variación del periodo (%)"].mean()
            avg_rsi = dashboard["RSI"].mean()

            st.markdown("### 📊 Indicadores principales")
            m1, m2, m3, m4 = st.columns(4)

            m1.metric("Activos analizados", len(dashboard))
            m2.metric(
                "Mayor variación",
                f"{best['Activo']}",
                f"{best['Variación del periodo (%)']:+.2f}%"
            )
            m3.metric("Variación promedio", f"{avg_change:+.2f}%")
            m4.metric(
                "RSI promedio",
                f"{avg_rsi:.2f}" if pd.notna(avg_rsi) else "N/D"
            )

            st.markdown("### 🧠 Lectura general del mercado")

            positive_assets = (
                dashboard["Variación del periodo (%)"] > 0
            ).sum()
            negative_assets = (
                dashboard["Variación del periodo (%)"] < 0
            ).sum()
            neutral_assets = (
                dashboard["Variación del periodo (%)"] == 0
            ).sum()

            if positive_assets > negative_assets:
                market_reading = (
                    "La mayoría de los activos presenta una variación "
                    "histórica positiva durante el periodo seleccionado."
                )
            elif negative_assets > positive_assets:
                market_reading = (
                    "La mayoría de los activos presenta una variación "
                    "histórica negativa durante el periodo seleccionado."
                )
            else:
                market_reading = (
                    "Los activos presentan un comportamiento mixto o "
                    "equilibrado durante el periodo seleccionado."
                )

            st.info(
                f"{market_reading} "
                f"Activos positivos: {positive_assets} | "
                f"Activos negativos: {negative_assets} | "
                f"Sin variación: {neutral_assets}. "
                "Esta lectura describe datos históricos y no anticipa movimientos futuros."
            )

            st.markdown("### 📈 Sentimiento general del mercado")

            if positive_assets > negative_assets:
                st.success(
                    "🟢 Sentimiento positivo: predominan las variaciones históricas positivas."
                )
            elif negative_assets > positive_assets:
                st.error(
                    "🔴 Sentimiento negativo: predominan las variaciones históricas negativas."
                )
            else:
                st.warning(
                    "🟡 Sentimiento mixto: no existe predominio de variaciones positivas o negativas."
                )

            st.caption(
                "Indicador descriptivo basado en variaciones históricas. "
                "No representa una predicción."
            )

            st.markdown("### 🏆 Ranking de activos")

            ranking = dashboard[
                ["Activo", "Variación del periodo (%)"]
            ].copy()
            ranking = ranking.sort_values(
                "Variación del periodo (%)",
                ascending=False
            ).reset_index(drop=True)
            ranking.insert(0, "Posición", range(1, len(ranking) + 1))

            st.dataframe(ranking, width="stretch", hide_index=True)

            st.markdown("#### 📊 Gráfico del ranking")
            chart_ranking = ranking.set_index("Activo")

            chart_data = pd.DataFrame({
                "Variación positiva (%)": chart_ranking[
                    "Variación del periodo (%)"
                ].where(
                    chart_ranking["Variación del periodo (%)"] > 0
                ),
                "Variación negativa (%)": chart_ranking[
                    "Variación del periodo (%)"
                ].where(
                    chart_ranking["Variación del periodo (%)"] < 0
                )
            })

            st.bar_chart(chart_data, horizontal=True)

            st.markdown("### 🥇 Mejor y peor rendimiento")

            best_asset = dashboard.loc[
                dashboard["Variación del periodo (%)"].idxmax()
            ]
            worst_asset = dashboard.loc[
                dashboard["Variación del periodo (%)"].idxmin()
            ]

            col_best, col_worst = st.columns(2)

            col_best.metric(
                "🥇 Mejor rendimiento",
                best_asset["Activo"],
                f'{best_asset["Variación del periodo (%)"]:+.2f}%'
            )
            col_worst.metric(
                "📉 Menor rendimiento",
                worst_asset["Activo"],
                f'{worst_asset["Variación del periodo (%)"]:+.2f}%'
            )

            st.markdown("#### Comparación rápida")

            st.dataframe(
                dashboard.style.format({
                    "Último cierre": "{:.2f}",
                    "Variación del periodo (%)": "{:+.2f}%",
                    "RSI": "{:.2f}",
                    "MACD": "{:.3f}"
                }),
                width="stretch",
                hide_index=True
            )

            left, right = st.columns(2)

            with left:
                fig, ax = plt.subplots(figsize=(7, 3.6))
                colors = [
                    "#25c6a5" if x >= 0 else "#ef6a75"
                    for x in dashboard["Variación del periodo (%)"]
                ]
                ax.bar(
                    dashboard["Activo"],
                    dashboard["Variación del periodo (%)"],
                    color=colors
                )
                ax.axhline(0, color="gray", linewidth=.8)
                ax.set_title("Variación histórica por activo (%)")
                ax.tick_params(axis="x", rotation=25)
                ax.grid(axis="y", alpha=.2)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with right:
                fig, ax = plt.subplots(figsize=(7, 3.6))
                ax.bar(dashboard["Activo"], dashboard["RSI"], color="#38bdf8")
                ax.axhline(70, linestyle="--", linewidth=1, color="#ef6a75")
                ax.axhline(30, linestyle="--", linewidth=1, color="#25c6a5")
                ax.set_ylim(0, 100)
                ax.set_title("RSI comparativo")
                ax.tick_params(axis="x", rotation=25)
                ax.grid(axis="y", alpha=.2)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.download_button(
                "Descargar resumen general CSV",
                data=dashboard.to_csv(index=False).encode("utf-8-sig"),
                file_name="dashboard_resumen_activos.csv",
                mime="text/csv"
            )
            st.download_button(
                "📄 Descargar informe general PDF",
                data=create_dashboard_pdf(dashboard, period_label),
                file_name="informe_general_mercado.pdf",
                mime="application/pdf"
            )

            if st.button("💾 Guardar análisis en historial"):
                save_analysis_history(dashboard, period_label)
                st.success("Análisis guardado correctamente en el historial.")

            st.info(
                "Las lecturas SMA y RSI son indicadores descriptivos. "
                "No constituyen predicciones ni recomendaciones de inversión."
            )

        with tab1:
            st.subheader("📈 Análisis de mercado")

            chosen_name = st.selectbox(
                "Selecciona un activo",
                options=[name for name in selected_assets if ASSETS[name] in valid]
            )
            ticker = ASSETS[chosen_name]
            df = valid[ticker]
            last = df.iloc[-1]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Último cierre", f"{last['Close']:,.2f}")
            c2.metric(
                "RSI",
                f"{last['RSI']:.2f}" if pd.notna(last["RSI"]) else "N/D"
            )
            c3.metric(
                "MACD",
                f"{last['MACD']:.3f}" if pd.notna(last["MACD"]) else "N/D"
            )
            c4.metric(
                "Histograma",
                f"{last['Histogram']:.3f}"
                if pd.notna(last["Histogram"]) else "N/D"
            )

            fig, ax = plt.subplots(figsize=(11, 4))
            ax.plot(df.index, df["Close"], label="Cierre")
            ax.plot(df.index, df["SMA_5"], label="Media 5")
            ax.plot(df.index, df["SMA_10"], label="Media 10")
            ax.set_title(f"{chosen_name}: precio y medias móviles")
            ax.set_xlabel("Fecha")
            ax.set_ylabel("Precio ajustado")
            ax.grid(alpha=0.25)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

            fig2, ax2 = plt.subplots(figsize=(11, 3))
            ax2.plot(df.index, df["RSI"], label="RSI")
            ax2.axhline(70, linestyle="--", linewidth=1)
            ax2.axhline(30, linestyle="--", linewidth=1)
            ax2.set_ylim(0, 100)
            ax2.set_title("RSI (referencias orientativas 30/70)")
            ax2.grid(alpha=0.25)
            ax2.legend()
            st.pyplot(fig2)
            plt.close(fig2)

            st.dataframe(
                df[
                    ["Close", "SMA_5", "SMA_10", "RSI",
                     "MACD", "Signal", "Histogram"]
                ].tail(10).round(3),
                width="stretch"
            )

            st.divider()
            st.subheader("🤖 Asistente inteligente de mercado")

            interpretation = explain_market_state(last)

            st.markdown("#### Interpretación de los indicadores")

            for observation in interpretation["observations"]:
                st.write("•", observation)

            st.divider()
            st.markdown("#### Clasificación de las condiciones")

            classification = interpretation["classification"]

            if classification == "Condiciones alcistas":
                st.success(f"📈 {classification}")
            elif classification == "Condiciones bajistas":
                st.error(f"📉 {classification}")
            elif classification == "Condiciones mixtas":
                st.warning(f"⚖️ {classification}")
            else:
                st.info(f"ℹ️ {classification}")

            st.write(interpretation["explanation"])

            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "Lecturas positivas",
                interpretation["positive_count"]
            )
            col2.metric(
                "Lecturas negativas",
                interpretation["negative_count"]
            )
            col3.metric(
                "Lecturas neutrales",
                interpretation["neutral_count"]
            )
            col4.metric(
                "Grupos disponibles",
                interpretation["available_count"]
            )

            st.info(interpretation["disclaimer"])

        with tab2:
            st.subheader("⚖️ Comparativa de activos")

            rows = []

            for ticker, df in valid.items():
                last = df.iloc[-1]
                distance = (
                    ((last["SMA_5"] / last["SMA_10"]) - 1) * 100
                    if pd.notna(last["SMA_5"])
                    and pd.notna(last["SMA_10"])
                    and last["SMA_10"] != 0
                    else np.nan
                )

                rows.append({
                    "Activo": ticker,
                    "Fecha": df.index[-1].strftime("%Y-%m-%d"),
                    "Cierre": last["Close"],
                    "RSI": last["RSI"],
                    "MACD": last["MACD"],
                    "Histograma": last["Histogram"],
                    "Distancia medias (%)": distance
                })

            comparison = pd.DataFrame(rows).sort_values("Activo")
            st.dataframe(comparison.round(3), width="stretch")

            metric = st.selectbox(
                "Indicador para comparar",
                ["RSI", "Distancia medias (%)", "MACD", "Histograma"]
            )

            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(comparison["Activo"], comparison[metric])
            ax.axhline(0, linewidth=0.8)
            ax.set_title(f"Comparación: {metric}")
            ax.grid(axis="y", alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)

            st.download_button(
                "Descargar comparación CSV",
                data=comparison.to_csv(index=False).encode("utf-8"),
                file_name="comparacion_activos.csv",
                mime="text/csv"
            )

        with tab3:
            st.subheader("🧪 Laboratorio de estrategias")

            sim_name = st.selectbox(
                "Activo para simular",
                options=[name for name in selected_assets if ASSETS[name] in valid],
                key="sim_asset"
            )
            sim_ticker = ASSETS[sim_name]
            simulation = backtest_educational(valid[sim_ticker])

            st.warning(
                "Esto es una simulación retrospectiva simplificada. "
                "No incluye comisiones, deslizamiento ni impuestos; "
                "no representa resultados futuros ni una recomendación."
            )

            if "message" in simulation:
                st.info(simulation["message"])
            else:
                a, b, c = st.columns(3)
                a.metric(
                    "Variación histórica del activo",
                    f"{simulation['market_return']:.2f}%"
                )
                b.metric(
                    "Simulación SMA 5/10",
                    f"{simulation['strategy_return']:.2f}%"
                )
                c.metric(
                    "Tiempo expuesto",
                    f"{simulation['exposure']:.1f}%"
                )

                d, e, f = st.columns(3)
                d.metric("Operaciones cerradas", simulation["trade_count"])
                e.metric(
                    "Porcentaje de aciertos",
                    f"{simulation['win_rate']:.1f}%"
                )
                f.metric(
                    "Máxima caída (drawdown)",
                    f"{simulation['max_drawdown']:.2f}%"
                )

                st.caption(
                    f"Operaciones cerradas: {simulation['trade_count']} · "
                    f"Positivas: {simulation['wins']} · "
                    f"Negativas: {simulation['losses']}. "
                    "El porcentaje de aciertos se calcula solo con operaciones cerradas."
                )

                series = simulation["series"]
                equity = (1 + series["Strategy_Return"]).cumprod()
                benchmark = (1 + series["Market_Return"]).cumprod()

                fig, ax = plt.subplots(figsize=(11, 4))
                ax.plot(equity.index, equity, label="Simulación SMA 5/10")
                ax.plot(
                    benchmark.index,
                    benchmark,
                    label="Activo (referencia)"
                )
                ax.set_title("Crecimiento hipotético de 1 unidad")
                ax.set_ylabel("Valor hipotético")
                ax.grid(alpha=0.25)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

                st.subheader("📋 Registro de operaciones simuladas")
                trades = simulation["trades"]

                if trades.empty:
                    st.info(
                        "No se generaron tramos de exposición para este periodo."
                    )
                else:
                    st.dataframe(
                        trades.style.format({
                            "Precio de entrada (aprox.)": "{:.2f}",
                            "Precio de salida / valoración": "{:.2f}",
                            "Rendimiento (%)": "{:.2f}%"
                        }),
                        width="stretch",
                        hide_index=True
                    )

                    st.download_button(
                        "Descargar historial CSV",
                        data=trades.to_csv(index=False).encode("utf-8"),
                        file_name=f"historial_simulado_{sim_ticker}.csv",
                        mime="text/csv"
                    )

                st.download_button(
                    "📄 Descargar informe de simulación PDF",
                    data=create_simulation_pdf(sim_ticker, simulation),
                    file_name=f"informe_simulacion_{sim_ticker}.pdf",
                    mime="application/pdf"
                )

                st.caption(
                    "Las fechas y precios son una reconstrucción educativa de los "
                    "tramos en que la regla SMA 5/10 mantuvo exposición. "
                    "No son órdenes reales. Los precios de entrada se aproximan "
                    "usando el cierre previo a la señal."
                )

        with tab4:
            st.subheader("📚 Historial de análisis")
            history = load_analysis_history()

            if history.empty:
                st.info(
                    "Todavía no hay análisis guardados. Ve al Dashboard y pulsa "
                    "Guardar análisis en historial."
                )
            else:
                history_filtered = history.copy()
                st.markdown("### 🔎 Filtrar registros")

                if "Activo" in history_filtered.columns:
                    assets = sorted(
                        history_filtered["Activo"].dropna().unique().tolist()
                    )
                    selected_asset = st.selectbox(
                        "Seleccionar activo",
                        ["Todos"] + assets
                    )

                    if selected_asset != "Todos":
                        history_filtered = history_filtered[
                            history_filtered["Activo"] == selected_asset
                        ]

                if "Fecha de análisis" in history_filtered.columns:
                    history_filtered["Fecha de análisis"] = pd.to_datetime(
                        history_filtered["Fecha de análisis"],
                        errors="coerce"
                    )
                    valid_dates = history_filtered[
                        "Fecha de análisis"
                    ].dropna()

                    if not valid_dates.empty:
                        min_date = valid_dates.min().date()
                        max_date = valid_dates.max().date()

                        date_range = st.date_input(
                            "Filtrar por fechas",
                            value=(min_date, max_date),
                            min_value=min_date,
                            max_value=max_date
                        )

                        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                            start_date, end_date = date_range
                            history_filtered = history_filtered[
                                history_filtered["Fecha de análisis"].dt.date.between(
                                    start_date,
                                    end_date
                                )
                            ]

                st.markdown("### Resultados")
                st.dataframe(
                    history_filtered,
                    width="stretch",
                    hide_index=True
                )
                st.caption(
                    f"Registros encontrados: {len(history_filtered)}"
                )

                st.markdown("### 📊 Gráficos históricos")

                if not history_filtered.empty:
                    chart_data = history_filtered.copy()

                    if "Último cierre" in chart_data.columns:
                        st.markdown("#### Evolución del último cierre")
                        price_chart = chart_data.pivot_table(
                            index="Fecha de análisis",
                            columns="Activo",
                            values="Último cierre",
                            aggfunc="last"
                        )
                        st.line_chart(price_chart)

                    if "RSI" in chart_data.columns:
                        st.markdown("#### Evolución del RSI")
                        rsi_chart = chart_data.pivot_table(
                            index="Fecha de análisis",
                            columns="Activo",
                            values="RSI",
                            aggfunc="last"
                        )
                        st.line_chart(rsi_chart)

                    if "MACD" in chart_data.columns:
                        st.markdown("#### Evolución del MACD")
                        macd_chart = chart_data.pivot_table(
                            index="Fecha de análisis",
                            columns="Activo",
                            values="MACD",
                            aggfunc="last"
                        )
                        st.line_chart(macd_chart)
                else:
                    st.info("No hay registros para mostrar gráficos.")

                st.download_button(
                    "📥 Descargar historial filtrado CSV",
                    data=history_filtered.to_csv(index=False).encode("utf-8-sig"),
                    file_name="historial_filtrado.csv",
                    mime="text/csv"
                )
                st.download_button(
                    "📥 Descargar historial completo CSV",
                    data=history.to_csv(index=False).encode("utf-8-sig"),
                    file_name="historial_completo_analisis.csv",
                    mime="text/csv"
                )


st.divider()
st.caption(
    "Uso educativo. Los indicadores técnicos y las simulaciones tienen limitaciones. "
    "Los resultados históricos no garantizan resultados futuros. No se realizan operaciones."
)
