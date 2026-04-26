import pandas as pd
from flask import Flask, jsonify, request
import joblib

app = Flask(__name__)

# -------------------- LOAD MODEL & SCALER --------------------
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

# -------------------- LOAD DATA --------------------
df = pd.read_csv('BhavCopy_NSE_CM.csv')

# -------------------- CLEANING --------------------
df.columns = df.columns.str.strip()

# Rename columns (same as Jupyter)
df.rename(columns={
    'TradDt': 'DATE',
    'TckrSymb': 'SYMBOL',
    'OpnPric': 'OPEN',
    'HghPric': 'HIGH',
    'LwPric': 'LOW',
    'ClsPric': 'CLOSE',
    'TtlTradgVol': 'VOLUME'
}, inplace=True)

# Filter only equity stocks
df = df[df['SctySrs'] == 'EQ']

# Keep only needed columns
df = df[['DATE','SYMBOL','OPEN','HIGH','LOW','CLOSE','VOLUME']]

# Convert date
df['DATE'] = pd.to_datetime(df['DATE'], errors='coerce')
df = df.dropna()

# Sort
df = df.sort_values(by='DATE')

# -------------------- FEATURE ENGINEERING --------------------
df['Daily Return'] = (df['CLOSE'] - df['OPEN']) / df['OPEN']

df['MA_7'] = df['CLOSE'].rolling(7).mean()
df['MA_7'] = df['MA_7'].fillna(df['MA_7'].mean())   # ✅ FIXED (no chained assignment)

# -------------------- FEATURES --------------------
features = ['OPEN','HIGH','LOW','VOLUME','MA_7','Daily Return']

X = df[features]

# -------------------- API ROUTES --------------------

# 1. Companies
@app.route('/companies')
def companies():
    return jsonify(df['SYMBOL'].unique().tolist())

# 2. Last 30 days data
@app.route('/data/<symbol>')
def data(symbol):
    d = df[df['SYMBOL'] == symbol.upper()]
    return jsonify(d.tail(30).to_dict(orient='records'))

# 3. Summary
@app.route('/summary/<symbol>')
def summary(symbol):
    d = df[df['SYMBOL'] == symbol.upper()]

    if d.empty:
        return jsonify({"error": "Invalid symbol"})

    return jsonify({
        "52W High": float(d['HIGH'].max()),
        "52W Low": float(d['LOW'].min()),
        "Average Close": float(d['CLOSE'].mean())
    })

# 4. Compare
@app.route('/compare')
def compare():
    s1 = request.args.get('symbol1')
    s2 = request.args.get('symbol2')

    d1 = df[df['SYMBOL'] == s1.upper()]
    d2 = df[df['SYMBOL'] == s2.upper()]

    if d1.empty or d2.empty:
        return jsonify({"error": "Invalid symbols"})

    return jsonify({
        s1: float(d1['CLOSE'].mean()),
        s2: float(d2['CLOSE'].mean())
    })

# 5. Prediction (ML)
@app.route('/predict/<symbol>')
def predict(symbol):
    d = df[df['SYMBOL'] == symbol.upper()]

    if d.empty:
        return jsonify({"error": "Invalid symbol"})

    latest = d.tail(1)[features]

    # Apply scaling
    latest_scaled = scaler.transform(latest)

    prediction = model.predict(latest_scaled)

    return jsonify({
        "Predicted Close Price": float(prediction[0])
    })

# -------------------- RUN --------------------
if __name__ == '__main__':
    app.run(debug=True)