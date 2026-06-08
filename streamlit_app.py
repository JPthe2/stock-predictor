import sys
import os
from datetime import datetime

import streamlit as st

# Make the Django project package importable for the pipeline
ROOT = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(ROOT, "stock_predictor"))

try:
    from predictor.pipeline import run_pipeline
except Exception as e:
    st.error(f"Failed to import pipeline: {e}")
    raise


st.set_page_config(page_title="Stock Predictor", layout="wide")

st.title("Stock Predictor — Streamlit UI")

with st.sidebar:
    st.header("Inputs")
    ticker = st.text_input("Ticker (e.g. AAPL, TSLA, BTC)", value="AAPL")
    period = st.selectbox("History period", options=["1y", "2y", "5y"], index=1)
    run = st.button("Run pipeline")

if run:
    with st.spinner("Running pipeline (may take a few minutes)..."):
        try:
            out = run_pipeline(ticker, period=period)
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            raise

    st.subheader(f"Ticker: {out.get('ticker')} — Best model: {out.get('best_model')}")

    # Show history chart
    history = out.get('history', {})
    if history:
        import pandas as pd

        df_hist = pd.DataFrame({
            'date': pd.to_datetime(history.get('dates', [])),
            'price': history.get('prices', []),
        }).set_index('date')

        st.line_chart(df_hist['price'])

    # Show metrics and future predictions per model
    results = out.get('results', {})
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Model Metrics (summary)**")
        rows = []
        for name, info in results.items():
            m = info.get('metrics', {})
            rows.append({
                'model': name,
                'MAE': m.get('MAE'),
                'RMSE': m.get('RMSE'),
                'MAPE': m.get('MAPE'),
            })
        import pandas as pd

        st.table(pd.DataFrame(rows).set_index('model'))

    with cols[1]:
        st.markdown("**Future Predictions (next days)**")
        best = out.get('best_model')
        if best and best in results:
            future = results[best].get('future', [])
            df_fut = None
            try:
                last_date = pd.to_datetime(history.get('dates', [])[-1])
                future_dates = pd.bdate_range(start=last_date, periods=len(future)+1)[1:]
                df_fut = pd.DataFrame({'date': future_dates.strftime('%Y-%m-%d'), 'predicted_price': future})
            except Exception:
                df_fut = pd.DataFrame({'predicted_price': future})

            st.table(df_fut)

    st.markdown("---")
    st.markdown("**All models: sample predicted vs actual curves**")
    for name, info in results.items():
        st.write(name)
        pred_curve = info.get('pred_curve', [])
        actual_curve = info.get('actual_curve', [])
        try:
            import pandas as pd

            idx = range(len(pred_curve))
            df = pd.DataFrame({'pred': pred_curve, 'actual': actual_curve}, index=idx)
            st.line_chart(df)
        except Exception:
            st.write('Could not plot curves for', name)

    st.success("Pipeline completed")
