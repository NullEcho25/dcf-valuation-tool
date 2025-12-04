import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import statsmodels.api as sm
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="DCF Valuation Tool",
    page_icon="📊",
    layout="wide"
)

# Credit spreads lookup table (Damodaran, November 2025)
CREDIT_SPREADS = [
    {"GreaterThan": -100000, "LessThan": 0.199999,  "Rating": "D2/D",     "Spread": 19.00},
    {"GreaterThan": 0.2,      "LessThan": 0.649999,  "Rating": "C2/C",     "Spread": 15.50},
    {"GreaterThan": 0.65,     "LessThan": 0.799999,  "Rating": "Ca2/CC",   "Spread": 10.10},
    {"GreaterThan": 0.8,      "LessThan": 1.249999,  "Rating": "Caa/CCC",  "Spread": 7.28},
    {"GreaterThan": 1.25,     "LessThan": 1.499999,  "Rating": "B3/B-",    "Spread": 4.42},
    {"GreaterThan": 1.5,      "LessThan": 1.749999,  "Rating": "B2/B",     "Spread": 3.00},
    {"GreaterThan": 1.75,     "LessThan": 1.999999,  "Rating": "B1/B+",    "Spread": 2.61},
    {"GreaterThan": 2.0,      "LessThan": 2.2499999, "Rating": "Ba2/BB",   "Spread": 1.83},
    {"GreaterThan": 2.25,     "LessThan": 2.49999,   "Rating": "Ba1/BB+",  "Spread": 1.55},
    {"GreaterThan": 2.5,      "LessThan": 2.999999,  "Rating": "Baa2/BBB", "Spread": 1.20},
    {"GreaterThan": 3.0,      "LessThan": 4.249999,  "Rating": "A3/A-",    "Spread": 0.95},
    {"GreaterThan": 4.25,     "LessThan": 5.499999,  "Rating": "A2/A",     "Spread": 0.85},
    {"GreaterThan": 5.5,      "LessThan": 6.499999,  "Rating": "A1/A+",    "Spread": 0.77},
    {"GreaterThan": 6.5,      "LessThan": 8.499999,  "Rating": "Aa2/AA",   "Spread": 0.60},
    {"GreaterThan": 8.5,      "LessThan": 100000,    "Rating": "Aaa/AAA",  "Spread": 0.45},
]

# Utility functions
def get_credit_spread_by_rating(rating, credit_spreads):
    """Returns the credit spread for a given credit rating."""
    for entry in credit_spreads:
        if entry["Rating"].strip().upper() == rating.strip().upper():
            return entry["Spread"] / 100
    return np.nan

@st.cache_data(ttl=3600)
def fetch_market_data(ticker_symbol, index_symbol='^GSPC', period='5y', interval='1mo'):
    """Fetch historical price data for stock and market index."""
    try:
        stock_data = yf.download(ticker_symbol, period=period, interval=interval, progress=False)
        index_data = yf.download(index_symbol, period=period, interval=interval, progress=False)
        return stock_data, index_data
    except Exception as e:
        st.error(f"Error fetching market data: {e}")
        return None, None

@st.cache_data(ttl=3600)
def fetch_company_info(ticker_symbol):
    """Fetch company financial information."""
    try:
        ticker = yf.Ticker(ticker_symbol)
        info = ticker.info
        # Convert to basic Python types to ensure serializability
        return {
            'market_cap': float(info.get('marketCap', 0)) if info.get('marketCap') else 0,
            'total_debt': float(info.get('totalDebt', 0)) if info.get('totalDebt') else 0,
            'company_name': str(info.get('longName', ticker_symbol))
        }
    except Exception as e:
        st.error(f"Error fetching company info: {e}")
        return None

@st.cache_data(ttl=3600)
def fetch_financial_statements(ticker_symbol):
    """Fetch financial statements for historical analysis."""
    try:
        ticker = yf.Ticker(ticker_symbol)

        # Get annual financial statements
        income_stmt = ticker.financials.T.sort_index()
        balance_sheet = ticker.balance_sheet.T.sort_index()
        cash_flow = ticker.cashflow.T.sort_index()

        return {
            'income_statement': income_stmt,
            'balance_sheet': balance_sheet,
            'cash_flow': cash_flow
        }
    except Exception as e:
        st.error(f"Error fetching financial statements: {e}")
        return None

def calculate_beta(stock_data, index_data, risk_free_rate):
    """Calculate beta using OLS regression."""
    try:
        stock_returns = stock_data['Close'].pct_change().dropna() - risk_free_rate
        index_returns = index_data['Close'].pct_change().dropna() - risk_free_rate

        aligned_returns = pd.merge(stock_returns, index_returns,
                                   left_index=True, right_index=True, how='inner')
        aligned_returns.columns = ['stock_returns', 'index_returns']

        if aligned_returns.empty:
            st.error("No overlapping return data between stock and index")
            return None, None, None

        X = sm.add_constant(aligned_returns['index_returns'])
        y = aligned_returns['stock_returns']
        model = sm.OLS(y, X).fit()
        beta = model.params['index_returns']

        return beta, model, aligned_returns
    except Exception as e:
        st.error(f"Error calculating beta: {e}")
        return None, None, None

def calculate_wacc(market_cap, total_debt, cost_of_equity, cost_of_debt, marg_tax_rate):
    """Calculate WACC."""
    total_value = market_cap + total_debt
    w_E = market_cap / total_value
    w_D = total_debt / total_value
    wacc = w_E * cost_of_equity + w_D * cost_of_debt * (1 - marg_tax_rate)
    return wacc, w_E, w_D

# Main app
st.title("📊 DCF Valuation Tool")
st.markdown("### Comprehensive company valuation using Discounted Cash Flow analysis")
st.markdown("---")

# Create tabs - ALL VISIBLE FROM THE START
tab_home, tab_wacc, tab_historical, tab_dcf = st.tabs([
    "🏠 Home",
    "📈 WACC Calculator",
    "📊 Historical Analysis",
    "💰 DCF Model"
])

# TAB 0: HOME/WELCOME
with tab_home:
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        ## Welcome to the DCF Valuation Tool

        This application provides a complete framework for performing Discounted Cash Flow (DCF)
        valuation analysis on publicly traded companies.

        ### How to Use This Tool:

        1. **Start by entering a ticker symbol** in the sidebar (e.g., MSFT, AAPL, GOOGL)
        2. **Navigate through the tabs** above to perform different analyses
        3. **Customize parameters** in the sidebar for each module
        4. **View results** with detailed breakdowns and visualizations

        ### Features by Tab:

        #### 📈 WACC Calculator
        Calculate the Weighted Average Cost of Capital using:
        - Real-time market data from yfinance
        - Beta calculation via OLS regression (5 years monthly data)
        - Credit spread lookup based on firm rating (Damodaran table)
        - Confidence intervals for uncertainty analysis

        #### 📊 Historical Analysis
        Analyze historical financial metrics including:
        - Revenue and EBIT growth rates over time
        - Profit margins (Gross, EBIT, EBITDA)
        - Net Working Capital trends
        - Reinvestment rates and patterns
        - Free Cash Flow calculations
        - NOPAT analysis

        #### 💰 DCF Model
        Generate model-implied share prices using:
        - Customizable projection assumptions
        - Free Cash Flow projections
        - Terminal value calculations (Gordon Growth Model)
        - Enterprise and equity value computations
        - Sensitivity analysis with confidence intervals
        - Visual comparison with current market prices

        ### Getting Started

        👈 **Enter a ticker symbol in the sidebar and click through the tabs above to begin your analysis!**
        """)

    with col2:
        st.markdown("### Quick Facts")
        st.info("""
        **Data Sources:**
        - yfinance API
        - Damodaran Credit Spreads
        - Market indices (S&P 500, Dow, NASDAQ)

        **Analysis Period:**
        - 5 years historical
        - 10 years projection

        **Key Metrics:**
        - WACC
        - Beta (with R²)
        - Growth Rates
        - Margins
        - FCF
        - Share Price
        """)

        st.markdown("### Example Companies")
        st.code("""
MSFT - Microsoft
AAPL - Apple
GOOGL - Google
TSLA - Tesla
AMZN - Amazon
META - Meta
NVDA - NVIDIA
        """)

        st.markdown("### Default Assumptions")
        st.info("""
        - Risk-Free Rate: 4.5%
        - EMRP: 5%
        - Marginal Tax: 25%
        - Effective Tax: 19%
        - Steady Growth: 3%
        """)

# Sidebar for common inputs
st.sidebar.header("📍 Company Selection")

ticker_symbol = st.sidebar.text_input(
    "Ticker Symbol",
    value="MSFT",
    help="Enter the stock ticker symbol"
).upper()

st.sidebar.markdown("---")
st.sidebar.header("⚙️ General Parameters")

risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (%)",
    min_value=0.0,
    max_value=20.0,
    value=4.5,
    step=0.1,
    help="10-year Treasury yield"
) / 100

scale_factor = 1_000_000
eff_tax_rate = st.sidebar.number_input(
    "Effective Tax Rate (%)",
    min_value=0.0,
    max_value=100.0,
    value=19.0,
    step=0.5,
    help="Effective corporate tax rate for NOPAT calculations"
) / 100

# TAB 1: WACC Calculator
with tab_wacc:
    st.header("Weighted Average Cost of Capital")

    # Fetch company info
    with st.spinner(f"Fetching data for {ticker_symbol}..."):
        company_info = fetch_company_info(ticker_symbol)

    if company_info is None:
        st.error(f"Could not fetch data for ticker: {ticker_symbol}")
    else:
        # Display company header
        st.markdown(f"## {company_info['company_name']} ({ticker_symbol})")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Market Cap", f"${company_info['market_cap']/scale_factor:,.2f}M")
        with col2:
            st.metric("Total Debt", f"${company_info['total_debt']/scale_factor:,.2f}M")
        with col3:
            total_value = company_info['market_cap'] + company_info['total_debt']
            st.metric("Enterprise Value", f"${total_value/scale_factor:,.2f}M")

        st.markdown("---")

        col1, col2 = st.columns([1, 3])

        with col1:
            st.subheader("Parameters")

            available_ratings = [entry["Rating"] for entry in CREDIT_SPREADS]
            firm_rating = st.selectbox(
                "Firm Credit Rating",
                options=available_ratings,
                index=available_ratings.index("Aaa/AAA") if "Aaa/AAA" in available_ratings else 0
            )

            emrp = st.number_input(
                "EMRP (%)",
                min_value=0.0,
                max_value=20.0,
                value=5.0,
                step=0.1
            ) / 100

            marg_tax_rate = st.number_input(
                "Marginal Tax Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=25.0,
                step=0.5
            ) / 100

            index_symbol = st.selectbox(
                "Market Index",
                options=["^GSPC", "^DJI", "^IXIC"],
                index=0,
                format_func=lambda x: {"^GSPC": "S&P 500", "^DJI": "Dow Jones", "^IXIC": "NASDAQ"}[x]
            )

            calculate_wacc_btn = st.button("Calculate WACC", type="primary", use_container_width=True)

        with col2:
            if calculate_wacc_btn:
                with st.spinner("Calculating WACC..."):
                    # Fetch market data
                    stock_data, index_data = fetch_market_data(ticker_symbol, index_symbol)

                    if stock_data is None or index_data is None:
                        st.stop()

                    # Calculate Beta
                    st.subheader("📊 Beta Calculation")
                    beta, model, aligned_returns = calculate_beta(stock_data, index_data, risk_free_rate)

                    if beta is None:
                        st.stop()

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Beta", f"{beta:.3f}")
                        beta_ci = model.conf_int().loc['index_returns']
                        st.write(f"**95% CI:** [{beta_ci[0]:.3f}, {beta_ci[1]:.3f}]")
                        st.write(f"**R²:** {model.rsquared:.3f}")

                    with col_b:
                        with st.expander("View Regression Details"):
                            st.text(model.summary())

                    st.divider()

                    # Cost of Equity
                    st.subheader("💰 Cost of Equity")
                    cost_of_equity = risk_free_rate + beta * emrp
                    beta_lower = beta_ci[0]
                    beta_upper = beta_ci[1]
                    cost_of_equity_lower = risk_free_rate + beta_lower * emrp
                    cost_of_equity_upper = risk_free_rate + beta_upper * emrp

                    st.write(f"**{risk_free_rate:.2%}** + **{beta:.3f}** × **{emrp:.2%}** = **{cost_of_equity:.2%}**")

                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Lower (95% CI)", f"{cost_of_equity_lower:.2%}")
                    with col_b:
                        st.metric("Cost of Equity", f"{cost_of_equity:.2%}")
                    with col_c:
                        st.metric("Upper (95% CI)", f"{cost_of_equity_upper:.2%}")

                    st.divider()

                    # Cost of Debt
                    st.subheader("💳 Cost of Debt")
                    credit_spread = get_credit_spread_by_rating(firm_rating, CREDIT_SPREADS)
                    cost_of_debt = risk_free_rate + credit_spread

                    st.write(f"**{risk_free_rate:.2%}** + **{credit_spread:.2%}** = **{cost_of_debt:.2%}**")

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Credit Rating", firm_rating)
                    with col_b:
                        st.metric("Cost of Debt", f"{cost_of_debt:.2%}")

                    st.divider()

                    # WACC
                    st.subheader("🎯 WACC Results")
                    wacc, w_E, w_D = calculate_wacc(
                        company_info['market_cap'],
                        company_info['total_debt'],
                        cost_of_equity,
                        cost_of_debt,
                        marg_tax_rate
                    )

                    wacc_lower, _, _ = calculate_wacc(
                        company_info['market_cap'],
                        company_info['total_debt'],
                        cost_of_equity_lower,
                        cost_of_debt,
                        marg_tax_rate
                    )

                    wacc_upper, _, _ = calculate_wacc(
                        company_info['market_cap'],
                        company_info['total_debt'],
                        cost_of_equity_upper,
                        cost_of_debt,
                        marg_tax_rate
                    )

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Equity Weight", f"{w_E:.2%}")
                    with col_b:
                        st.metric("Debt Weight", f"{w_D:.2%}")

                    st.success("### Final WACC")
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Lower WACC", f"{wacc_lower:.2%}")
                    with col_b:
                        st.metric("**WACC**", f"{wacc:.2%}")
                    with col_c:
                        st.metric("Upper WACC", f"{wacc_upper:.2%}")

                    # Store in session state
                    st.session_state['wacc'] = wacc
                    st.session_state['wacc_lower'] = wacc_lower
                    st.session_state['wacc_upper'] = wacc_upper
            else:
                st.info("👈 Set your parameters and click 'Calculate WACC' to begin")

# TAB 2: Historical Analysis
with tab_historical:
    st.header("Historical Financial Analysis")

    # Fetch company info
    with st.spinner(f"Fetching data for {ticker_symbol}..."):
        company_info = fetch_company_info(ticker_symbol)

    if company_info is None:
        st.error(f"Could not fetch data for ticker: {ticker_symbol}")
    else:
        st.markdown(f"## {company_info['company_name']} ({ticker_symbol})")
        st.markdown("---")

        if st.button("Analyze Historical Data", type="primary"):
            with st.spinner("Fetching financial statements..."):
                financials = fetch_financial_statements(ticker_symbol)

                if financials is None:
                    st.stop()

                income_stmt = financials['income_statement'] / scale_factor
                balance_sheet = financials['balance_sheet'] / scale_factor
                cash_flow = financials['cash_flow'] / scale_factor

                # Income Statement Analysis
                st.subheader("📈 Income Statement Metrics")

                # Revenue and EBIT
                if 'Total Revenue' in income_stmt.columns and 'EBIT' in income_stmt.columns:
                    revenue_growth = income_stmt['Total Revenue'].pct_change()
                    ebit_growth = income_stmt['EBIT'].pct_change()

                    # Margins
                    gross_margin = income_stmt['Gross Profit'] / income_stmt['Total Revenue'] if 'Gross Profit' in income_stmt.columns else None
                    ebit_margin = income_stmt['EBIT'] / income_stmt['Total Revenue']
                    ebitda_margin = income_stmt['EBITDA'] / income_stmt['Total Revenue'] if 'EBITDA' in income_stmt.columns else None

                    # Create metrics dataframe
                    metrics_df = pd.DataFrame({
                        'Revenue Growth': revenue_growth,
                        'EBIT Growth': ebit_growth,
                        'EBIT Margin': ebit_margin,
                    })

                    if gross_margin is not None:
                        metrics_df['Gross Margin'] = gross_margin
                    if ebitda_margin is not None:
                        metrics_df['EBITDA Margin'] = ebitda_margin

                    # Display
                    col1, col2 = st.columns(2)

                    with col1:
                        st.write("**Revenue & EBIT (in millions)**")
                        display_df = income_stmt[['Total Revenue', 'EBIT', 'Gross Profit']].dropna()
                        st.dataframe(display_df.style.format("${:,.2f}"), use_container_width=True)

                    with col2:
                        st.write("**Growth Rates & Margins**")
                        st.dataframe(metrics_df.dropna().style.format("{:.2%}"), use_container_width=True)

                st.divider()

                # Balance Sheet Analysis
                st.subheader("💼 Balance Sheet Metrics")

                # Calculate NWC
                if all(col in balance_sheet.columns for col in ['Current Assets', 'Current Liabilities']):
                    adj_current_assets = balance_sheet['Current Assets']
                    if 'Cash Cash Equivalents And Short Term Investments' in balance_sheet.columns:
                        adj_current_assets = adj_current_assets - balance_sheet['Cash Cash Equivalents And Short Term Investments']

                    adj_current_liabilities = balance_sheet['Current Liabilities']
                    if 'Current Debt And Capital Lease Obligation' in balance_sheet.columns:
                        adj_current_liabilities = adj_current_liabilities - balance_sheet['Current Debt And Capital Lease Obligation']

                    nwc = adj_current_assets - adj_current_liabilities
                    change_in_nwc = nwc.diff()

                    nwc_df = pd.DataFrame({
                        'Net Working Capital': nwc,
                        'Change in NWC': change_in_nwc
                    })

                    st.write("**Net Working Capital Analysis (in millions)**")
                    st.dataframe(nwc_df.dropna().style.format("${:,.2f}"), use_container_width=True)

                st.divider()

                # Cash Flow Analysis
                st.subheader("💵 Cash Flow Metrics")

                if 'Capital Expenditure' in cash_flow.columns and 'Depreciation And Amortization' in cash_flow.columns:
                    capex = -cash_flow['Capital Expenditure']  # Make positive
                    da = cash_flow['Depreciation And Amortization']

                    # Calculate reinvestment
                    reinvestment = capex - da
                    if 'change_in_nwc' in locals():
                        reinvestment = reinvestment + change_in_nwc

                    # Calculate NOPAT
                    if 'EBIT' in income_stmt.columns:
                        nopat = income_stmt['EBIT'] * (1 - eff_tax_rate)

                        # Align indices
                        common_dates = nopat.index.intersection(reinvestment.index)
                        nopat_aligned = nopat.loc[common_dates]
                        reinvestment_aligned = reinvestment.loc[common_dates]

                        # Calculate reinvestment rate
                        reinv_rate = reinvestment_aligned / nopat_aligned

                        # FCF
                        fcf = nopat_aligned * (1 - reinv_rate)

                        cash_metrics_df = pd.DataFrame({
                            'CapEx': capex.loc[common_dates],
                            'D&A': da.loc[common_dates],
                            'Reinvestment': reinvestment_aligned,
                            'NOPAT': nopat_aligned,
                            'Reinv Rate': reinv_rate,
                            'FCF': fcf
                        })

                        col1, col2 = st.columns(2)

                        with col1:
                            st.write("**Cash Flow Components (in millions)**")
                            st.dataframe(
                                cash_metrics_df[['CapEx', 'D&A', 'Reinvestment']].dropna().style.format("${:,.2f}"),
                                use_container_width=True
                            )

                        with col2:
                            st.write("**FCF Analysis**")
                            fcf_display = pd.DataFrame({
                                'NOPAT': nopat_aligned,
                                'Reinv Rate': reinv_rate,
                                'FCF': fcf
                            })

                            formatted_df = fcf_display.dropna().style.format({
                                'NOPAT': "${:,.2f}",
                                'Reinv Rate': "{:.2%}",
                                'FCF': "${:,.2f}"
                            })
                            st.dataframe(formatted_df, use_container_width=True)

                        # Store metrics in session state
                        st.session_state['historical_metrics'] = cash_metrics_df

                st.success("✅ Historical analysis complete!")
        else:
            st.info("👆 Click the button above to analyze historical financial data")

# TAB 3: DCF Model
with tab_dcf:
    st.header("DCF Valuation Model")

    # Fetch company info
    with st.spinner(f"Fetching data for {ticker_symbol}..."):
        company_info = fetch_company_info(ticker_symbol)

    if company_info is None:
        st.error(f"Could not fetch data for ticker: {ticker_symbol}")
        st.stop()

    st.markdown(f"## {company_info['company_name']} ({ticker_symbol})")
    st.markdown("---")

    # Check if WACC has been calculated
    if 'wacc' not in st.session_state:
        st.warning("⚠️ WACC has not been calculated yet. Please go to the WACC Calculator tab first, or enter WACC manually below.")

        col1, col2, col3 = st.columns(3)
        with col1:
            manual_wacc_lower = st.number_input("Lower WACC (%)", min_value=0.0, max_value=50.0, value=7.96, step=0.1) / 100
        with col2:
            manual_wacc = st.number_input("WACC (%)", min_value=0.0, max_value=50.0, value=9.25, step=0.1) / 100
        with col3:
            manual_wacc_upper = st.number_input("Upper WACC (%)", min_value=0.0, max_value=50.0, value=10.54, step=0.1) / 100

        wacc = manual_wacc
        wacc_lower = manual_wacc_lower
        wacc_upper = manual_wacc_upper
    else:
        wacc = st.session_state['wacc']
        wacc_lower = st.session_state['wacc_lower']
        wacc_upper = st.session_state['wacc_upper']

        st.success(f"✅ Using WACC from calculator: **{wacc:.2%}** (CI: {wacc_lower:.2%} - {wacc_upper:.2%})")

    st.markdown("---")

    # Projection assumptions
    st.subheader("📋 Projection Assumptions")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.write("**General Settings**")

        projection_years = st.number_input(
            "Projection Period (years)",
            min_value=5,
            max_value=15,
            value=10,
            step=1
        )

        ss_growth = st.number_input(
            "Steady-State Growth Rate (%)",
            min_value=0.0,
            max_value=10.0,
            value=3.0,
            step=0.1,
            help="Terminal growth rate (perpetuity)"
        ) / 100

        st.write("**Default Pattern Options**")
        pattern_type = st.radio(
            "Select pattern",
            ["Conservative", "Moderate", "Aggressive", "Custom"],
            index=1
        )

    with col2:
        st.write("**Year-by-Year Assumptions**")

        # Generate default patterns based on selection
        if pattern_type == "Conservative":
            default_growth = [0.08, 0.07, 0.06, 0.06, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03][:projection_years]
            default_margin = [0.40] * projection_years
            default_reinv = [0.35, 0.30, 0.25, 0.20] + [0.20] * (projection_years - 4)
        elif pattern_type == "Moderate":
            default_growth = [0.15, 0.12, 0.10, 0.10, 0.08, 0.08, 0.06, 0.06, 0.05, 0.04][:projection_years]
            default_margin = [0.45] * projection_years
            default_reinv = [0.40, 0.35, 0.30, 0.25] + [0.20] * (projection_years - 4)
        elif pattern_type == "Aggressive":
            default_growth = [0.20, 0.18, 0.15, 0.15, 0.12, 0.10, 0.08, 0.08, 0.06, 0.05][:projection_years]
            default_margin = [0.50] * projection_years
            default_reinv = [0.50, 0.45, 0.40, 0.30] + [0.25] * (projection_years - 4)
        else:  # Custom
            default_growth = [0.10] * projection_years
            default_margin = [0.40] * projection_years
            default_reinv = [0.30] * projection_years

        # Create input fields for each year
        growth_inputs = st.text_input(
            "Revenue Growth Rates (%)",
            value=", ".join([f"{g*100:.1f}" for g in default_growth]),
            help="Comma-separated values for each year"
        )

        margin_inputs = st.text_input(
            "EBIT Margins (%)",
            value=", ".join([f"{m*100:.1f}" for m in default_margin]),
            help="Comma-separated values for each year"
        )

        reinv_inputs = st.text_input(
            "Reinvestment Rates (%)",
            value=", ".join([f"{r*100:.1f}" for r in default_reinv]),
            help="Comma-separated values for each year"
        )

    # Parse inputs
    try:
        growth_pattern = [float(x.strip())/100 for x in growth_inputs.split(',')]
        ebit_margin_pattern = [float(x.strip())/100 for x in margin_inputs.split(',')]
        reinv_rate_pattern = [float(x.strip())/100 for x in reinv_inputs.split(',')]

        # Validate lengths
        if len(growth_pattern) != projection_years:
            st.error(f"Growth rates must have {projection_years} values")
            st.stop()
        if len(ebit_margin_pattern) != projection_years:
            st.error(f"EBIT margins must have {projection_years} values")
            st.stop()
        if len(reinv_rate_pattern) != projection_years:
            st.error(f"Reinvestment rates must have {projection_years} values")
            st.stop()

    except ValueError:
        st.error("Invalid input format. Please enter comma-separated numbers.")
        st.stop()

    st.markdown("---")

    # Calculate DCF button
    if st.button("🚀 Calculate DCF Valuation", type="primary", use_container_width=True):
        with st.spinner("Calculating DCF valuation..."):
            try:
                # Fetch LTM data
                ticker = yf.Ticker(ticker_symbol)
                quarterly_financials = ticker.quarterly_financials.T.sort_index()

                if quarterly_financials.empty:
                    st.error("No quarterly financial data available")
                    st.stop()

                # Get last 4 quarters for LTM
                ltm_data = quarterly_financials.iloc[-4:]

                if 'Total Revenue' not in ltm_data.columns:
                    st.error("Revenue data not available")
                    st.stop()

                ltm_revenue = ltm_data['Total Revenue'].sum() / scale_factor
                most_recent_date = ltm_data.index[-1]

                st.success(f"✅ LTM Revenue: ${ltm_revenue:,.2f}M (as of {most_recent_date.date()})")

                # Create projections DataFrame
                years = list(range(1, projection_years + 1))
                projections_df = pd.DataFrame({
                    'Year': years,
                    'Growth Rate': growth_pattern,
                    'EBIT Margin': ebit_margin_pattern,
                    'Reinvestment Rate': reinv_rate_pattern
                })

                # Calculate revenue projections
                current_revenue = ltm_revenue
                revenue_projections = []

                for growth in growth_pattern:
                    current_revenue = current_revenue * (1 + growth)
                    revenue_projections.append(current_revenue)

                projections_df['Revenue'] = revenue_projections

                # Calculate EBIT
                projections_df['EBIT'] = projections_df['Revenue'] * projections_df['EBIT Margin']

                # Calculate NOPAT
                projections_df['NOPAT'] = projections_df['EBIT'] * (1 - eff_tax_rate)

                # Calculate FCF
                projections_df['FCF'] = projections_df['NOPAT'] * (1 - projections_df['Reinvestment Rate'])

                # Display projections
                st.subheader("📊 Financial Projections")

                display_projections = projections_df[['Year', 'Revenue', 'EBIT', 'NOPAT', 'FCF']].copy()
                st.dataframe(
                    display_projections.style.format({
                        'Year': '{:.0f}',
                        'Revenue': '${:,.2f}',
                        'EBIT': '${:,.2f}',
                        'NOPAT': '${:,.2f}',
                        'FCF': '${:,.2f}'
                    }),
                    use_container_width=True
                )

                st.divider()

                # Calculate DCF for three WACC scenarios
                def calculate_share_price(wacc_val, projections):
                    # Validate WACC vs growth rate
                    if wacc_val <= ss_growth:
                        return None, "WACC must be greater than steady-state growth rate"

                    # Calculate PV of FCF
                    discount_periods = np.arange(1, len(projections) + 1)
                    pv_fcf = projections['FCF'] / (1 + wacc_val) ** discount_periods

                    # Calculate Terminal Value
                    final_fcf = projections['FCF'].iloc[-1]
                    terminal_value = final_fcf * (1 + ss_growth) / (wacc_val - ss_growth)

                    # PV of Terminal Value
                    pv_terminal = terminal_value / (1 + wacc_val) ** len(projections)

                    # Enterprise Value
                    enterprise_value = pv_fcf.sum() + pv_terminal

                    # Get additional company data
                    info = ticker.info
                    total_debt = float(info.get('totalDebt', 0)) / scale_factor if info.get('totalDebt') else 0
                    total_cash = float(info.get('totalCash', 0)) / scale_factor if info.get('totalCash') else 0
                    shares_outstanding = float(info.get('sharesOutstanding', 0))

                    # Equity Value
                    equity_value = enterprise_value - total_debt + total_cash

                    # Share Price
                    if shares_outstanding > 0:
                        share_price = (equity_value * scale_factor) / shares_outstanding
                    else:
                        return None, "Shares outstanding data not available"

                    return {
                        'pv_fcf': pv_fcf,
                        'terminal_value': terminal_value,
                        'pv_terminal': pv_terminal,
                        'enterprise_value': enterprise_value,
                        'total_debt': total_debt,
                        'total_cash': total_cash,
                        'equity_value': equity_value,
                        'shares_outstanding': shares_outstanding,
                        'share_price': share_price
                    }, None

                # Calculate for all three WACC scenarios
                results = {}
                for label, wacc_val in [('Lower', wacc_lower), ('Base', wacc), ('Upper', wacc_upper)]:
                    result, error = calculate_share_price(wacc_val, projections_df)
                    if error:
                        st.error(f"{label} scenario: {error}")
                        st.stop()
                    results[label] = result

                # Display DCF Results
                st.subheader("💰 DCF Valuation Results")

                base_result = results['Base']

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("PV of FCF", f"${base_result['pv_fcf'].sum():,.2f}M")
                with col2:
                    st.metric("Terminal Value", f"${base_result['terminal_value']:,.2f}M")
                with col3:
                    st.metric("PV of Terminal Value", f"${base_result['pv_terminal']:,.2f}M")

                st.divider()

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Enterprise Value", f"${base_result['enterprise_value']:,.2f}M")
                    st.metric("Less: Total Debt", f"${base_result['total_debt']:,.2f}M")
                    st.metric("Plus: Cash", f"${base_result['total_cash']:,.2f}M")
                with col2:
                    st.metric("Equity Value", f"${base_result['equity_value']:,.2f}M")
                    st.metric("Shares Outstanding", f"{base_result['shares_outstanding']/1e9:.2f}B")

                st.divider()

                # Share price with sensitivity
                st.success("### Model-Implied Share Price")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Bear Case (Upper WACC)",
                        f"${results['Upper']['share_price']:,.2f}",
                        help=f"Using WACC = {wacc_upper:.2%}"
                    )
                with col2:
                    st.metric(
                        "Base Case",
                        f"${results['Base']['share_price']:,.2f}",
                        help=f"Using WACC = {wacc:.2%}"
                    )
                with col3:
                    st.metric(
                        "Bull Case (Lower WACC)",
                        f"${results['Lower']['share_price']:,.2f}",
                        help=f"Using WACC = {wacc_lower:.2%}"
                    )

                # Get current market price
                try:
                    current_price = ticker.info.get('currentPrice', None)
                    if current_price:
                        st.divider()
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Current Market Price", f"${current_price:.2f}")
                        with col2:
                            upside = (results['Base']['share_price'] - current_price) / current_price
                            st.metric("Upside/(Downside)", f"{upside:.1%}")

                        # Visualization
                        st.subheader("📈 Valuation Comparison")

                        import plotly.graph_objects as go

                        fig = go.Figure()

                        # Add historical price (last year)
                        stock_data = yf.download(ticker_symbol, period='1y', progress=False)

                        if not stock_data.empty:
                            # Add shaded region FIRST (so it's behind other lines)
                            x_range = stock_data.index.tolist()

                            # Create filled area for valuation range
                            fig.add_trace(go.Scatter(
                                x=x_range + x_range[::-1],
                                y=[results['Lower']['share_price']] * len(x_range) + [results['Upper']['share_price']] * len(x_range),
                                fill='toself',
                                fillcolor='rgba(0,176,246,0.2)',
                                line=dict(color='rgba(255,255,255,0)'),
                                name='Valuation Range',
                                showlegend=True,
                                hoverinfo='skip'
                            ))

                            # Add historical price line
                            fig.add_trace(go.Scatter(
                                x=stock_data.index,
                                y=stock_data['Close'],
                                name='Historical Price',
                                line=dict(color='#1f77b4', width=2.5),
                                mode='lines'
                            ))

                            # Add valuation reference lines
                            fig.add_trace(go.Scatter(
                                x=[stock_data.index[0], stock_data.index[-1]],
                                y=[results['Base']['share_price'], results['Base']['share_price']],
                                name=f"Base Case: ${results['Base']['share_price']:.2f}",
                                line=dict(color='green', width=3, dash='dash'),
                                mode='lines'
                            ))

                            fig.add_trace(go.Scatter(
                                x=[stock_data.index[0], stock_data.index[-1]],
                                y=[results['Lower']['share_price'], results['Lower']['share_price']],
                                name=f"Bull Case: ${results['Lower']['share_price']:.2f}",
                                line=dict(color='lightgreen', width=2, dash='dot'),
                                mode='lines'
                            ))

                            fig.add_trace(go.Scatter(
                                x=[stock_data.index[0], stock_data.index[-1]],
                                y=[results['Upper']['share_price'], results['Upper']['share_price']],
                                name=f"Bear Case: ${results['Upper']['share_price']:.2f}",
                                line=dict(color='red', width=2, dash='dot'),
                                mode='lines'
                            ))

                            fig.update_layout(
                                title=f"{ticker_symbol} - DCF Valuation vs Market Price",
                                xaxis_title="Date",
                                yaxis_title="Share Price ($)",
                                hovermode='x unified',
                                height=500,
                                showlegend=True,
                                legend=dict(
                                    yanchor="top",
                                    y=0.99,
                                    xanchor="left",
                                    x=0.01
                                )
                            )

                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.warning("Could not fetch historical stock data for visualization")

                except Exception as e:
                    st.warning(f"Could not fetch current market price: {e}")

                # Summary table
                st.divider()
                st.subheader("📋 Summary")

                summary_data = {
                    'Metric': [
                        'WACC (Lower/Base/Upper)',
                        'Projection Period',
                        'Terminal Growth Rate',
                        'LTM Revenue',
                        'Final Year FCF',
                        'Terminal Value',
                        'Enterprise Value',
                        'Share Price (Bear/Base/Bull)'
                    ],
                    'Value': [
                        f"{wacc_lower:.2%} / {wacc:.2%} / {wacc_upper:.2%}",
                        f"{projection_years} years",
                        f"{ss_growth:.2%}",
                        f"${ltm_revenue:,.2f}M",
                        f"${base_result['pv_fcf'].iloc[-1]:,.2f}M",
                        f"${base_result['terminal_value']:,.2f}M",
                        f"${base_result['enterprise_value']:,.2f}M",
                        f"${results['Upper']['share_price']:.2f} / ${results['Base']['share_price']:.2f} / ${results['Lower']['share_price']:.2f}"
                    ]
                }

                st.table(pd.DataFrame(summary_data))

            except Exception as e:
                st.error(f"Error calculating DCF: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
    else:
        st.info("👆 Configure your assumptions above and click 'Calculate DCF Valuation' to generate the model")
