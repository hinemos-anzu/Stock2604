# config.py
# All constants, tickers, and hyperparameters for the US-Japan Sector Lead-Lag Strategy

# --- US Sector ETFs (SPDR Select Sector, 11本) ---
US_TICKERS = ["XLK", "XLF", "XLE", "XLY", "XLP", "XLV", "XLI", "XLB", "XLRE", "XLU", "XLC"]

# --- Japan Sector ETFs (TOPIX-17, 17本) ---
JP_TICKERS = [
    "1615.T",  # Banks (銀行業)
    "1617.T",  # Foods (食料品)
    "1618.T",  # Energy Resources (エネルギー資源)
    "1619.T",  # Construction & Materials (建設・資材)
    "1620.T",  # Raw Materials & Chemicals (素材・化学)
    "1621.T",  # Pharmaceuticals (医薬品)
    "1622.T",  # Automobiles & Transportation Equipment (自動車・輸送機)
    "1623.T",  # Steel & Nonferrous Metals (鉄鋼・非鉄)
    "1624.T",  # Machinery (機械)
    "1625.T",  # Electric Appliances & Precision Instruments (電機・精密)
    "1626.T",  # IT & Services (情報通信・サービス他)
    "1627.T",  # Electric Power & Gas (電気・ガス)
    "1628.T",  # Transportation & Logistics (運輸・物流)
    "1629.T",  # Trading Companies & Wholesalers (商社・卸売)
    "1630.T",  # Retail Trade (小売)
    "1631.T",  # Financials excl. Banks (金融（除く銀行）)
    "1632.T",  # Real Estate (不動産)
]

N_US = len(US_TICKERS)    # 11
N_JP = len(JP_TICKERS)    # 17
N_TOTAL = N_US + N_JP     # 28

# --- Sector Style Categorization for Σ_prior ---
CYCLICAL_US = ["XLK", "XLY", "XLI", "XLB", "XLF"]
DEFENSIVE_US = ["XLP", "XLV", "XLU", "XLRE", "XLC", "XLE"]

CYCLICAL_JP = [
    "1615.T",  # Banks
    "1622.T",  # Automobiles
    "1623.T",  # Steel & Nonferrous
    "1624.T",  # Machinery
    "1625.T",  # Electric Appliances
    "1626.T",  # IT & Services
    "1629.T",  # Trading Companies
    "1630.T",  # Retail
    "1631.T",  # Financials excl. Banks
    "1632.T",  # Real Estate
]
DEFENSIVE_JP = [
    "1617.T",  # Foods
    "1618.T",  # Energy Resources
    "1619.T",  # Construction & Materials
    "1620.T",  # Raw Materials & Chemicals
    "1621.T",  # Pharmaceuticals
    "1627.T",  # Electric Power & Gas
    "1628.T",  # Transportation & Logistics
]

# --- Hyperparameters ---
LAMBDA = 0.10         # Regularization weight: 10% data, 90% prior
LOOKBACK = 252        # Rolling window for sample correlation matrix
K_COMPONENTS = 3      # Number of principal components to retain
BURNIN = 252          # Days of warmup before first trade

# --- Backtest Period ---
START_DATE = "2015-01-01"
END_DATE   = "2025-12-31"

# --- Portfolio Construction ---
TOP_N_LONG  = 5       # Number of JP sectors to go long
TOP_N_SHORT = 5       # Number of JP sectors to go short

# --- Output ---
OUTPUT_DIR = "output"
