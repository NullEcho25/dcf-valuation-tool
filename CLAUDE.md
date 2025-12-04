# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Streamlit web application for performing Discounted Cash Flow (DCF) valuation analysis on publicly traded companies. The application provides an interactive interface for:

1. **WACC Calculation** - Computing Weighted Average Cost of Capital with sensitivity analysis
2. **Historical Analysis** - Analyzing historical financial metrics to inform projections
3. **DCF Valuation** - Generating model-implied share prices with visualization

The project is based on DCF valuation methodology using real-time financial data from yfinance and FRED APIs.

## Tech Stack

- **Streamlit**: Web application framework
- **pandas/numpy**: Data manipulation and calculations
- **yfinance**: Real-time company financial data
- **fredapi**: Risk-free rate data from FRED
- **statsmodels**: Statistical analysis (Beta calculation via OLS regression)
- **matplotlib/plotly**: Data visualization (prefer Plotly for Streamlit interactivity)

## Running the Application

Start the Streamlit app:
```bash
streamlit run app.py
```

Access the application at `http://localhost:8501`

## Required Dependencies

Install required packages:
```bash
pip install streamlit pandas numpy matplotlib plotly yfinance fredapi statsmodels
```

## Application Structure

### Recommended File Organization
```
├── app.py                  # Main Streamlit application entry point
├── pages/
│   ├── 1_WACC.py          # WACC calculation page
│   ├── 2_Historical.py    # Historical analysis page
│   └── 3_DCF_Model.py     # Full DCF valuation page
├── utils/
│   ├── data_fetcher.py    # Functions to fetch data from yfinance/FRED
│   ├── wacc_calculator.py # WACC calculation logic
│   ├── dcf_calculator.py  # DCF model calculations
│   └── visualizations.py  # Plotting functions
├── config/
│   └── constants.py       # Constants (credit spreads, default values)
└── CLAUDE.md
```

## Key Financial Calculations

### WACC Formula
```
WACC = w_E * k_E + w_D * k_D * (1-t)
```
Where:
- w_E, w_D = Equity and debt weights
- k_E = Cost of equity (from CAPM: r_f + Beta * EMRP)
- k_D = Cost of debt (r_f + credit spread)
- t = Marginal tax rate

### Beta Calculation
- OLS regression of excess stock returns vs excess market returns
- Use 5 years of monthly data
- Subtract risk-free rate from both stock and market returns

### FCF Calculation
```
Revenue → EBIT → NOPAT → FCF
FCF = NOPAT * (1 - Reinvestment Rate)
NOPAT = EBIT * (1 - Effective Tax Rate)
```

### Terminal Value
```
TV = FCF_final * (1 + steady_state_growth) / (WACC - steady_state_growth)
```

### Share Price
```
Enterprise Value = Sum(PV of FCF) + PV of Terminal Value
Equity Value = Enterprise Value - Total Debt + Cash
Share Price = Equity Value / Shares Outstanding
```

## Data Sources & API Requirements

### yfinance
- Company financials (Income Statement, Balance Sheet, Cash Flow Statement)
- Historical stock prices
- Company info (market cap, shares outstanding, debt levels)
- No API key required

### FRED API
- Risk-free rate (10-year Treasury yield, series: 'GS10')
- **Requires API key**: Set as environment variable or Streamlit secrets

### Credit Spreads
- Damodaran credit spread table (November 2025) embedded in code
- Maps credit ratings to default spreads

## Streamlit Best Practices for This App

### User Inputs
Use Streamlit widgets for key parameters:
- `st.text_input()` for ticker symbol
- `st.number_input()` for rates, growth assumptions
- `st.selectbox()` for credit ratings
- `st.slider()` for sensitivity analysis ranges

### Session State
Store calculated values in `st.session_state` to avoid recalculation:
- WACC values
- Historical metrics
- Projection dataframes
- Avoid re-fetching data unnecessarily

### Caching
Use `@st.cache_data` for:
- Data fetching functions (yfinance, FRED API calls)
- Heavy calculations (Beta regression, DCF model runs)

Example:
```python
@st.cache_data(ttl=3600)
def fetch_company_data(ticker):
    # Fetch and return data
    pass
```

### Layout
- Use `st.sidebar` for input parameters
- Use `st.tabs()` or multi-page structure for different sections
- Display results with `st.metric()` for key values
- Use `st.dataframe()` or `st.table()` for financial data
- Use `st.plotly_chart()` for interactive visualizations

### Error Handling
- Validate ticker symbols exist
- Handle API failures gracefully
- Check for division by zero (WACC vs growth rate in terminal value)
- Validate that projection lists are same length

## Default Values & Assumptions

- **Scale factor**: 1,000,000 (display in millions)
- **EMRP**: 5% (0.05)
- **Marginal tax rate**: 25% (0.25)
- **Effective tax rate**: 19% (0.19) - should be adjustable based on company
- **Steady-state growth**: 3% (0.03)
- **Market index for Beta**: S&P 500 (^GSPC)
- **Beta calculation period**: 5 years monthly data

## User Workflow

1. **Input ticker symbol** and basic company info (rating, tax rates)
2. **Calculate WACC** with confidence intervals from Beta regression
3. **Review historical analysis** to inform projection assumptions
4. **Set projection assumptions** (growth rates, margins, reinvestment rates)
5. **Run DCF model** to get share price estimate
6. **View sensitivity analysis** and compare to current market price
7. **Visualize results** with interactive charts

## Environment Setup

For FRED API key, use Streamlit secrets:
1. Create `.streamlit/secrets.toml`:
```toml
FRED_API_KEY = "your_api_key_here"
```
2. Access in code: `st.secrets["FRED_API_KEY"]`

Add `.streamlit/` to `.gitignore` to keep secrets private.
