# DCF Valuation Tool

A comprehensive Streamlit web application for performing Discounted Cash Flow (DCF) valuation analysis on publicly traded companies.

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

## 🚀 Live Demo

[View Live App](https://your-app-name.streamlit.app) *(Update this after deployment)*

## Features

### 📈 WACC Calculator
- Calculate Weighted Average Cost of Capital using real-time market data
- Beta calculation via OLS regression (5 years monthly data)
- Credit spread lookup based on firm rating (Damodaran table)
- Confidence intervals for uncertainty analysis

### 📊 Historical Analysis
- Revenue and EBIT growth rates
- Profit margins (Gross, EBIT, EBITDA)
- Net Working Capital trends
- Reinvestment rates and patterns
- Free Cash Flow calculations

### 💰 DCF Valuation Model
- Customizable projection assumptions (Conservative, Moderate, Aggressive patterns)
- Free Cash Flow projections
- Terminal value calculations (Gordon Growth Model)
- Model-implied share price with sensitivity analysis
- Interactive visualizations comparing DCF valuation to market prices

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/dcf-valuation-tool.git
cd dcf-valuation-tool

# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run app.py
```

## Usage

1. **Enter a ticker symbol** in the sidebar (e.g., MSFT, AAPL, GOOGL)
2. **Navigate through tabs**:
   - **Home**: Overview and instructions
   - **WACC Calculator**: Calculate cost of capital
   - **Historical Analysis**: Review historical financial metrics
   - **DCF Model**: Generate valuation with projections
3. **Customize parameters** as needed
4. **View results** with interactive charts and detailed breakdowns

## Data Sources

- **yfinance**: Real-time company financials and market data
- **Damodaran Credit Spreads**: November 2025 credit spread table

## Requirements

- Python 3.8+
- See `requirements.txt` for full list of dependencies

## Default Assumptions

- **Risk-Free Rate**: 4.5%
- **Equity Market Risk Premium (EMRP)**: 5%
- **Marginal Tax Rate**: 25%
- **Effective Tax Rate**: 19%
- **Steady-State Growth**: 3%
- **Market Index for Beta**: S&P 500

## Project Structure

```
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── CLAUDE.md          # Development documentation
├── README.md          # This file
└── .gitignore         # Git ignore rules
```

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Disclaimer

This tool is for educational and informational purposes only. The valuations generated should not be considered as investment advice. Always conduct thorough research and consult with financial professionals before making investment decisions.
