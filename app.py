import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scoring import score_transactions

st.set_page_config(page_title="TRACE Lite", layout="wide")
st.title("TRACE Lite — ассистент аналитика по поиску подозрительных транзакций")
st.caption(
    "Подсказка для проверки человеком: система не блокирует счета и не выносит обвинений."
)

uploaded = st.file_uploader("Загрузите CSV с транзакциями", type=["csv"])
df_raw = pd.read_csv(uploaded) if uploaded else pd.read_csv("transactions.csv")

try:
    df = score_transactions(df_raw)
except Exception as e:
    st.error(f"Ошибка валидации файла: {e}")
    st.stop()

accounts = set(df["sender_account"]).union(df["receiver_account"])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Транзакций", len(df))
c2.metric("Уникальных счетов", len(accounts))
c3.metric("Общая сумма", f"{df['amount'].sum():,.0f}")
c4.metric("Высокий риск (>=70)", int((df["risk_score"] >= 70).sum()))

st.download_button(
    "Скачать results.csv",
    df[["transaction_id", "risk_score"]].to_csv(index=False).encode("utf-8"),
    file_name="results.csv",
    mime="text/csv",
)

tab1, tab2, tab3 = st.tabs(["Данные", "Риски", "Граф"])

with tab1:
    st.dataframe(
        df[
            [
                "transaction_id",
                "timestamp",
                "sender_account",
                "receiver_account",
                "amount",
                "channel",
                "city",
                "risk_score",
                "risk_level",
            ]
        ],
        use_container_width=True,
    )

with tab2:
    min_score = st.slider("Минимальный риск-скор", 0, 100, 40)
    view = df[df["risk_score"] >= min_score].sort_values(
        "risk_score", ascending=False
    )
    st.dataframe(
        view[
            [
                "transaction_id",
                "sender_account",
                "receiver_account",
                "amount",
                "risk_score",
                "risk_level",
                "reasons",
            ]
        ],
        use_container_width=True,
    )
    if not view.empty:
        pick = st.selectbox("Операция для проверки", view["transaction_id"].tolist())
        if st.button("Отметить для проверки"):
            st.success(f"Операция {pick} добавлена в очередь аналитика (черновик).")

with tab3:
    high_acc = (
        df.sort_values("risk_score", ascending=False)["sender_account"]
        .unique()
        .tolist()
    )
    acc = st.selectbox("Счёт для графа (1–2 шага)", high_acc)
    G = nx.DiGraph()
    for _, r in df.iterrows():
        G.add_edge(r["sender_account"], r["receiver_account"], amount=r["amount"])
    nodes = {acc}
    for _ in range(2):
        nxt = set()
        for n in nodes:
            nxt.update(G.successors(n))
            nxt.update(G.predecessors(n))
        nodes |= nxt
    sub = G.subgraph(list(nodes)[:60])
    pos = nx.spring_layout(sub, seed=42)
    edge_x, edge_y = [], []
    for u, v in sub.edges():
        edge_x += [pos[u][0], pos[v][0], None]
        edge_y += [pos[u][1], pos[v][1], None]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1, color="#888"),
            hoverinfo="none",
        )
    )
    acc_risk = df.groupby("sender_account")["risk_score"].max().to_dict()
    nx_vals = [pos[n][0] for n in sub.nodes()]
    ny_vals = [pos[n][1] for n in sub.nodes()]
    colors = [
        "red"
        if acc_risk.get(n, 0) >= 70
        else ("orange" if acc_risk.get(n, 0) >= 40 else "steelblue")
        for n in sub.nodes()
    ]
    fig.add_trace(
        go.Scatter(
            x=nx_vals,
            y=ny_vals,
            mode="markers+text",
            text=list(sub.nodes()),
            textposition="top center",
            marker=dict(size=12, color=colors),
        )
    )
    st.plotly_chart(fig, use_container_width=True)
