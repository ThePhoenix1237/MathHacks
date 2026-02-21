import pygame
import sys
import random
import pandas as pd
import yfinance as yf

# --- Constants ---
WIDTH, HEIGHT = 950, 680
FPS = 30
STARTING_CASH = 10000
HISTORY_MONTHS = 36  # months of pre-game history (Jan 2012 - Jan 2015)

# varied stock portfolio from 2015
STOCK_LIST = ["MRK", "AAPL", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "JNJ", "WMT", "PG", "MA", "HD", "DIS", "BAC", "NFLX", "KO", "PEP", "CSCO", "INTC", "TSM", "ABT", "CRM", "NKE", "BB", "PSKY", "UA", "GME", "AMC", "PYPL", "CHGG", "TDOC", "BABA", "PTON", "RIVN", "BYND", "SNAP", "KSS", "F", "RICK", "EB", "HOOD", "SOFI", "DKNG", "PLTR", "COIN", "AFRM", "ROKU", "CLSK"]

# Display fruit names instead of real tickers
FRUIT_NAMES = [
    "Apple", "Banana", "Cherry", "Mango", "Grape", "Peach", "Lemon",
    "Orange", "Kiwi", "Plum", "Melon", "Fig", "Pear", "Lime", "Berry",
    "Guava", "Papaya", "Lychee", "Coconut", "Apricot", "Date", "Olive",
    "Quince", "Starfrt", "Dragonfr", "Avocado", "Kumquat", "Passion",
    "Rambtn", "Durian", "Jackfrt", "Pomelo", "Tangelo", "Plantain",
    "Clemntn", "Nectarn", "Persimn", "Mulbry", "Gooseby", "Currant",
    "Soursop", "Loquat", "Crabapp", "Tamarnd", "Boysnby", "Acai",
    "Cactus", "Longan", "Goji", "Satsuma"
]
TICKER_TO_FRUIT = {}  # built at runtime after data loads

def fname(ticker):
    """Get fruit display name for a ticker."""
    return TICKER_TO_FRUIT.get(ticker, ticker)

def calcSimpleMovingAvg(prices, months):
    simpleMovingAvg = sum(prices[-months:]) / months
    return simpleMovingAvg

def calcExpMovingAvg(prices, months):
    expMovingAvg = prices[-1] * (2/(months + 1)) + calcSimpleMovingAvg(prices[-months:], months-1) * (1 - (2/(months + 1)))
    return expMovingAvg

def calcMACD(prices):
    MACD = calcExpMovingAvg(prices, 12) - calcExpMovingAvg(prices, 26)
    return MACD

def calcRSI(prices):
    if len(prices) < 2:
        return 50
    loops = 1
    changePlus = []
    changeMinus = []

    while loops < len(prices):
        change = percentChange(prices[loops], prices[loops-1])
        if change > 0:
            changePlus.append(change)
        if change < 0:
            changeMinus.append(abs(change))
        loops += 1

    avg_gain = sum(changePlus) / len(prices) if changePlus else 0
    avg_loss = sum(changeMinus) / len(prices) if changeMinus else 0
    if avg_loss == 0:
        return 100
    RSI = 100 - (100 / (1 + (avg_gain / avg_loss)))
    return RSI


def percentChange(currentPrice, pastPrice):
    if pastPrice == 0:
        return 0
    change = ((currentPrice - pastPrice) / pastPrice) * 100
    return change

# Colors
BG = (25, 30, 55)
PANEL_BG = (35, 42, 72)
WHITE = (255, 255, 255)
LIGHT_BLUE = (173, 216, 230)
DARK_BLUE = (0, 0, 139)
GREEN = (80, 200, 80)
RED = (220, 70, 70)
YELLOW = (255, 220, 80)
GRAY = (140, 140, 140)
BTN_COLOR = (60, 120, 200)
BTN_HOVER = (80, 150, 240)
BTN_DISABLED = (60, 60, 80)
SELECTED_BG = (60, 60, 100)
ROW_ALT = (30, 36, 65)

# Game states
LOADING = "loading"
PLAYER_TURN = "player_turn"
AI_TURN = "ai_turn"
GAME_OVER = "game_over"


BENCHMARKS = ["SPY", "BRK-B"]  # S&P 500 and Buffett's Berkshire Hathaway

def fetch_stock_data():
    """Download real stock data for well-known S&P 500 tickers."""
    try:
        chosen = STOCK_LIST[:]
        # Include benchmarks in download but keep them separate
        all_tickers = chosen + [b for b in BENCHMARKS if b not in chosen]
        print(f"Downloading data for {len(all_tickers)} stocks (incl. benchmarks)...")

        # Download daily data (much more reliable than interval="1mo")
        df = yf.download(
            all_tickers,
            start="2012-01-01",
            end="2026-03-01",
            progress=False,
            auto_adjust=True
        )

        if df.empty:
            print("ERROR: yfinance returned empty data")
            return None, None, None

        # Extract close prices
        if isinstance(df.columns, pd.MultiIndex):
            close = df['Close']
        else:
            close = df[['Close']]
            close.columns = chosen[:1]

        # Drop columns with almost no data, forward-fill gaps within trading period
        close = close.dropna(axis=1, thresh=len(close) // 4)
        # Only forward-fill within a stock's active period (not after delisting)
        # Find the last valid index for each ticker
        last_valid = close.apply(lambda col: col.last_valid_index())
        close = close.ffill().bfill()

        # Resample daily data to monthly (first trading day of each month)
        close = close.resample("MS").first()

        # Build monthly price list: [{ticker: price, ...}, ...]
        # After a stock's last valid date, set price to 0 (delisted/bankrupt)
        dates = []
        prices_list = []
        for date, row in close.iterrows():
            date_str = date.strftime("%B %Y")
            dates.append(date_str)
            month_prices = {}
            for ticker in close.columns:
                val = row[ticker]
                if pd.notna(val) and val > 0:
                    # Check if this date is past the stock's last real data
                    if last_valid[ticker] is not None and date > last_valid[ticker]:
                        month_prices[ticker] = 0.0
                    else:
                        month_prices[ticker] = round(float(val), 2)
                else:
                    month_prices[ticker] = 0.0
            prices_list.append(month_prices)

        # Get final ticker list (those with data), excluding benchmarks
        tickers = [t for t in close.columns if t in prices_list[0] and t not in BENCHMARKS]
        tickers.sort()

        # Extract benchmark monthly prices
        benchmark_prices = {}
        for bm in BENCHMARKS:
            bm_list = []
            for mp in prices_list:
                bm_list.append(mp.pop(bm, 0.0))  # remove from game prices
            benchmark_prices[bm] = bm_list

        print(f"Loaded {len(tickers)} stocks, {len(dates)} months of data")
        return tickers, dates, prices_list, benchmark_prices

    except Exception as e:
        print(f"ERROR in fetch_stock_data: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None


class Player:
    def __init__(self, name):
        self.name = name
        self.cash = STARTING_CASH
        self.holdings = {}  # {ticker: num_shares} (negative = shorted)
        self.cost_basis = {}  # {ticker: avg_price_paid}

    def buy(self, ticker, price):
        if self.cash >= price:
            self.cash -= price
            old_shares = self.holdings.get(ticker, 0)
            old_cost = self.cost_basis.get(ticker, 0)
            self.holdings[ticker] = old_shares + 1
            if self.holdings[ticker] == 0:
                del self.holdings[ticker]
                self.cost_basis.pop(ticker, None)
            elif self.holdings[ticker] > 0:
                # Update average cost basis
                self.cost_basis[ticker] = (old_cost * max(old_shares, 0) + price) / self.holdings[ticker]
            return True
        return False

    def sell(self, ticker, price):
        if self.holdings.get(ticker, 0) > 0:
            self.cash += price
            self.holdings[ticker] -= 1
            if self.holdings[ticker] == 0:
                del self.holdings[ticker]
                self.cost_basis.pop(ticker, None)
            return True
        return False

    def short(self, ticker, price):
        """Short sell: borrow a share and sell it. You get cash now but owe the stock."""
        self.cash += price
        self.holdings[ticker] = self.holdings.get(ticker, 0) - 1
        if self.holdings[ticker] == 0:
            del self.holdings[ticker]
        return True

    def portfolio_value(self, prices):
        total = self.cash
        for ticker, shares in self.holdings.items():
            if ticker in prices:
                # Positive shares = owned, negative shares = shorted (owe the value)
                total += shares * prices[ticker]
        return total


class StockGame:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Stock Market Game - You vs Bot")
        self.clock = pygame.time.Clock()
        self.font_title = pygame.font.SysFont("Arial", 28, bold=True)
        self.font_med = pygame.font.SysFont("Arial", 18)
        self.font_small = pygame.font.SysFont("Arial", 14)
        self.font_btn = pygame.font.SysFont("Arial", 16, bold=True)

        self.state = LOADING
        self.tickers = []
        self.dates = []
        self.prices_list = []
        self.benchmark_prices = {}  # {ticker: [monthly prices]}
        self.round_num = 0
        self.game_start_round = 0  # set after data loads
        self.selected_stock = None
        self.scroll_offset = 0
        self.message = "Loading stock data..."
        self.bot_message = ""
        self.bot_msg_timer = 0

        self.player = Player("You")
        self.bot = Player("Bot")

        # Performance history for graph
        self.player_history = []
        self.bot_history = []

        # Track what the CHANGE column compares against
        self.change_ref_round = None  # None = previous month, int = specific round
        self.change_label = "CHG"

    def load_data(self):
        tickers, dates, prices_list, benchmark_prices = fetch_stock_data()
        if tickers is None or not tickers:
            self.message = "Failed to download stock data! Check terminal for errors."
            return False
        self.all_tickers = tickers  # full list of all available tickers
        self.dates = dates
        self.prices_list = prices_list
        self.benchmark_prices = benchmark_prices or {}
        # Start the game after HISTORY_MONTHS so graphs/indicators are ready
        self.game_start_round = min(HISTORY_MONTHS, len(prices_list) - 1)
        # Build ticker -> fruit name mapping for ALL tickers
        for i, t in enumerate(sorted(tickers)):
            TICKER_TO_FRUIT[t] = FRUIT_NAMES[i] if i < len(FRUIT_NAMES) else t
        # Pick 25 random tickers for this game
        self.pick_game_tickers()
        self.round_num = self.game_start_round
        self.message = "Click a stock, then BUY or SELL. Click END TURN when done."
        self.state = PLAYER_TURN
        self.bot_initial_invest()
        return True

    def pick_game_tickers(self):
        """Randomly select 25 tickers from the full pool and shuffle them."""
        pool = self.all_tickers[:]
        random.shuffle(pool)
        self.tickers = pool[:25]

    def current_prices(self):
        if self.round_num < len(self.prices_list):
            return self.prices_list[self.round_num]
        return {}

    def prev_prices(self):
        if self.round_num > 0:
            return self.prices_list[self.round_num - 1]
        return {}

    def current_date(self):
        if self.round_num < len(self.dates):
            return self.dates[self.round_num]
        return "End of Data"

    def bot_score_stocks(self):
        """Score each stock using SMA, EMA, MACD, RSI with equal weighting."""
        scores = {}
        for ticker in self.tickers:
            # Build non-zero price history up to current round
            hist = []
            for r in range(0, self.round_num + 1):
                p = self.prices_list[r].get(ticker, 0)
                if p > 0:
                    hist.append(p)

            if len(hist) < 26:
                scores[ticker] = 0
                continue

            cur_price = hist[-1]
            if cur_price <= 0:
                scores[ticker] = -10
                continue

            # SMA: price above SMA = bullish, below = bearish
            sma = calcSimpleMovingAvg(hist, 12)
            sma_score = (cur_price - sma) / sma if sma > 0 else 0

            # EMA: price above EMA = bullish, below = bearish
            ema = calcExpMovingAvg(hist, 12)
            ema_score = (cur_price - ema) / ema if ema > 0 else 0

            # MACD: positive = bullish, negative = bearish
            macd = calcMACD(hist)
            macd_score = macd / cur_price if cur_price > 0 else 0

            # RSI: <30 oversold (buy), >70 overbought (sell)
            rsi = calcRSI(hist)
            rsi_score = (50 - rsi) / 50  # maps 0->+1, 50->0, 100->-1

            # Weighted: SMA 10%, EMA 20%, MACD 40%, RSI 30%
            scores[ticker] = sma_score * 0.10 + ema_score * 0.20 + macd_score * 0.40 + rsi_score * 0.30

        return scores

    def bot_initial_invest(self):
        """Bot invests cash across top 8 stocks equally."""
        prices = self.current_prices()
        scores = self.bot_score_stocks()

        # Pick top 8 stocks with positive scores
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top = [(t, s) for t, s in ranked if s > 0 and t in prices and prices[t] > 0][:8]

        if not top:
            affordable = [t for t in self.tickers if t in prices and prices[t] > 0]
            top = [(t, 1) for t in affordable[:8]]

        if not top:
            return

        budget_per_stock = self.bot.cash / len(top)

        actions = []
        for ticker, _ in top:
            price = prices[ticker]
            num_shares = int(budget_per_stock // price) if price > 0 else 0
            for _ in range(num_shares):
                self.bot.buy(ticker, price)
            if num_shares > 0:
                actions.append(f"{fname(ticker)} x{num_shares}")

        self.bot_message = "Bot invested in: " + ", ".join(actions) if actions else "Bot invested!"
        self.bot_msg_timer = pygame.time.get_ticks()

    def bot_take_turn(self):
        """Bot rotates holdings into the top 8 indicator-scoring stocks each turn."""
        prices = self.current_prices()
        scores = self.bot_score_stocks()
        actions = []

        # Determine the top 8 stocks the Bot should hold right now
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        positive = [t for t, s in ranked if s > 0 and t in prices and prices[t] > 0][:8]
        if positive:
            top = set(positive)
        else:
            top = set(t for t, _ in ranked[:8] if t in prices and prices[t] > 0)

        # Sell everything NOT in the current top 8
        for ticker in list(self.bot.holdings.keys()):
            if ticker not in prices:
                continue
            shares = self.bot.holdings.get(ticker, 0)
            if shares > 0 and ticker not in top:
                for _ in range(shares):
                    self.bot.sell(ticker, prices[ticker])
                actions.append(f"Sold {fname(ticker)} x{shares}")

        # Buy into top 8, spending up to 30% of cash per turn (dollar-cost averaging)
        if self.bot.cash > 0 and top:
            buy_list = [t for t in top if t in prices and prices[t] > 0]
            if buy_list:
                spend_budget = self.bot.cash * 0.30
                budget_per = spend_budget / len(buy_list)
                for ticker in buy_list:
                    price = prices[ticker]
                    num_shares = int(budget_per // price) if price > 0 else 0
                    bought = 0
                    for _ in range(num_shares):
                        if self.bot.cash >= price:
                            self.bot.buy(ticker, price)
                            bought += 1
                    if bought > 0:
                        actions.append(f"Bought {fname(ticker)} x{bought}")

        self.bot_message = "Bot: " + " | ".join(actions) if actions else "Bot held positions"
        self.bot_msg_timer = pygame.time.get_ticks()

    def record_history(self):
        """Snapshot portfolio values for the performance graph."""
        prices = self.current_prices()
        self.player_history.append(self.player.portfolio_value(prices))
        self.bot_history.append(self.bot.portfolio_value(prices))

    def advance_round(self):
        self.record_history()
        self.round_num += 1
        if self.round_num >= len(self.prices_list):
            self.state = GAME_OVER
            return
        self.selected_stock = None
        self.change_ref_round = None
        self.change_label = "CHG"
        self.state = PLAYER_TURN
        self.message = "Click a stock, then BUY or SELL. Click END TURN when done."

    def draw_button(self, text, x, y, w, h, enabled=True):
        mouse = pygame.mouse.get_pos()
        rect = pygame.Rect(x, y, w, h)
        if not enabled:
            color = BTN_DISABLED
        elif rect.collidepoint(mouse):
            color = BTN_HOVER
        else:
            color = BTN_COLOR
        pygame.draw.rect(self.screen, color, rect, border_radius=6)
        label = self.font_btn.render(text, True, WHITE if enabled else GRAY)
        self.screen.blit(label, (x + w // 2 - label.get_width() // 2,
                                  y + h // 2 - label.get_height() // 2))
        return rect

    def draw_loading(self):
        self.screen.fill(BG)
        label = self.font_title.render("STOCK MARKET GAME", True, WHITE)
        self.screen.blit(label, (WIDTH // 2 - label.get_width() // 2, HEIGHT // 2 - 60))
        sub = self.font_med.render(self.message, True, LIGHT_BLUE)
        self.screen.blit(sub, (WIDTH // 2 - sub.get_width() // 2, HEIGHT // 2))

    def draw_game_over(self):
        self.screen.fill(BG)
        prices = self.prices_list[-1] if self.prices_list else {}
        p_val = self.player.portfolio_value(prices)
        a_val = self.bot.portfolio_value(prices)

        title = self.font_title.render("GAME OVER", True, WHITE)
        self.screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 80))

        # Your result
        your_label = self.font_med.render(f"Your Portfolio: ${p_val:,.2f}", True, LIGHT_BLUE)
        self.screen.blit(your_label, (WIDTH // 2 - your_label.get_width() // 2, 160))

        your_return = ((p_val - STARTING_CASH) / STARTING_CASH) * 100
        ret_color = GREEN if your_return >= 0 else RED
        your_ret = self.font_med.render(f"Return: {your_return:+.1f}%", True, ret_color)
        self.screen.blit(your_ret, (WIDTH // 2 - your_ret.get_width() // 2, 190))

        # Bot result
        ai_label = self.font_med.render(f"Bot Portfolio: ${a_val:,.2f}", True, LIGHT_BLUE)
        self.screen.blit(ai_label, (WIDTH // 2 - ai_label.get_width() // 2, 250))

        ai_return = ((a_val - STARTING_CASH) / STARTING_CASH) * 100
        ai_ret_color = GREEN if ai_return >= 0 else RED
        ai_ret = self.font_med.render(f"Return: {ai_return:+.1f}%", True, ai_ret_color)
        self.screen.blit(ai_ret, (WIDTH // 2 - ai_ret.get_width() // 2, 280))

        # Winner
        if p_val > a_val:
            winner = "YOU WIN!"
            w_color = GREEN
        elif a_val > p_val:
            winner = "BOT WINS!"
            w_color = RED
        else:
            winner = "TIE!"
            w_color = YELLOW

        w_label = self.font_title.render(winner, True, w_color)
        self.screen.blit(w_label, (WIDTH // 2 - w_label.get_width() // 2, 350))

        diff = abs(p_val - a_val)
        diff_label = self.font_med.render(f"Difference: ${diff:,.2f}", True, WHITE)
        self.screen.blit(diff_label, (WIDTH // 2 - diff_label.get_width() // 2, 400))

        hint = self.font_med.render("Click to play again  |  ESC to quit", True, GRAY)
        self.screen.blit(hint, (WIDTH // 2 - hint.get_width() // 2, 480))

    def draw_game(self):
        self.screen.fill(BG)
        prices = self.current_prices()
        prev = self.prev_prices()

        # --- Header ---
        date_text = self.current_date()
        game_round = self.round_num - self.game_start_round + 1
        total_game_rounds = len(self.prices_list) - self.game_start_round
        round_text = f"Round {game_round}/{total_game_rounds}"
        title = self.font_title.render("STOCK MARKET GAME", True, WHITE)
        self.screen.blit(title, (15, 8))
        date_lbl = self.font_med.render(f"{date_text}  ({round_text})", True, LIGHT_BLUE)
        self.screen.blit(date_lbl, (WIDTH - date_lbl.get_width() - 15, 12))

        # Cash display
        p_val = self.player.portfolio_value(prices)
        a_val = self.bot.portfolio_value(prices)
        cash_text = f"Your Cash: ${self.player.cash:,.0f}  (Total: ${p_val:,.0f})"
        ai_cash = f"Bot Cash: ${self.bot.cash:,.0f}  (Total: ${a_val:,.0f})"
        self.screen.blit(self.font_med.render(cash_text, True, GREEN), (15, 42))
        self.screen.blit(self.font_med.render(ai_cash, True, RED), (WIDTH // 2, 42))

        # --- Stock List (left panel) ---
        panel_x, panel_y = 10, 72
        panel_w, panel_h = 480, 480
        pygame.draw.rect(self.screen, PANEL_BG, (panel_x, panel_y, panel_w, panel_h), border_radius=8)

        # Render header labels at same x-positions as data columns
        hdr_y = panel_y + 6
        self.screen.blit(self.font_btn.render("NAME", True, YELLOW), (panel_x + 12, hdr_y))
        self.screen.blit(self.font_btn.render("PRICE", True, YELLOW), (panel_x + 80, hdr_y))
        self.screen.blit(self.font_btn.render(self.change_label, True, YELLOW), (panel_x + 155, hdr_y))
        self.screen.blit(self.font_btn.render("TOTAL", True, YELLOW), (panel_x + 230, hdr_y))
        self.screen.blit(self.font_btn.render("YOU", True, YELLOW), (panel_x + 310, hdr_y))
        self.screen.blit(self.font_btn.render("BOT", True, YELLOW), (panel_x + 395, hdr_y))

        row_h = 26
        max_visible = (panel_h - 30) // row_h
        visible_tickers = self.tickers[self.scroll_offset:self.scroll_offset + max_visible]

        self.stock_rects = {}
        for i, ticker in enumerate(visible_tickers):
            y = panel_y + 30 + i * row_h
            rect = pygame.Rect(panel_x + 2, y, panel_w - 4, row_h)
            self.stock_rects[ticker] = rect

            # Background
            if ticker == self.selected_stock:
                pygame.draw.rect(self.screen, SELECTED_BG, rect, border_radius=3)
            elif i % 2 == 1:
                pygame.draw.rect(self.screen, ROW_ALT, rect, border_radius=3)

            price = prices.get(ticker, 0)

            # Change column: compare to ref round (yearly after skip) or prev month
            if self.change_ref_round is not None:
                ref_prices = self.prices_list[self.change_ref_round]
            else:
                ref_prices = prev
            ref_price = ref_prices.get(ticker, price)
            if ref_price > 0:
                change = ((price - ref_price) / ref_price) * 100
            else:
                change = 0
            change_color = GREEN if change >= 0 else RED
            change_str = f"{change:+.1f}%"

            # Total column: change from game start
            start_price = self.prices_list[self.game_start_round].get(ticker, price)
            if start_price > 0:
                total_change = ((price - start_price) / start_price) * 100
            else:
                total_change = 0
            total_color = GREEN if total_change >= 0 else RED
            total_str = f"{total_change:+.0f}%"

            player_shares = self.player.holdings.get(ticker, 0)
            ai_shares = self.bot.holdings.get(ticker, 0)

            # Render row
            self.screen.blit(self.font_small.render(fname(ticker), True, WHITE), (panel_x + 12, y + 5))
            self.screen.blit(self.font_small.render(f"${price:,.2f}", True, WHITE), (panel_x + 80, y + 5))
            self.screen.blit(self.font_small.render(change_str, True, change_color), (panel_x + 155, y + 5))
            self.screen.blit(self.font_small.render(total_str, True, total_color), (panel_x + 230, y + 5))

            if player_shares > 0:
                self.screen.blit(self.font_small.render(f"x{player_shares}", True, GREEN), (panel_x + 310, y + 5))
            elif player_shares < 0:
                self.screen.blit(self.font_small.render(f"{player_shares}S", True, YELLOW), (panel_x + 310, y + 5))
            else:
                self.screen.blit(self.font_small.render("-", True, GRAY), (panel_x + 310, y + 5))

            if ai_shares > 0:
                self.screen.blit(self.font_small.render(f"x{ai_shares}", True, RED), (panel_x + 395, y + 5))
            elif ai_shares < 0:
                self.screen.blit(self.font_small.render(f"{ai_shares}S", True, YELLOW), (panel_x + 395, y + 5))
            else:
                self.screen.blit(self.font_small.render("-", True, GRAY), (panel_x + 395, y + 5))

        # Scroll indicators
        if self.scroll_offset > 0:
            self.screen.blit(self.font_small.render("^ scroll up ^", True, GRAY), (panel_x + 180, panel_y + 6))
        if self.scroll_offset + max_visible < len(self.tickers):
            self.screen.blit(self.font_small.render("v scroll down v", True, GRAY),
                           (panel_x + 170, panel_y + panel_h - 18))

        # --- Portfolio Panel (right) ---
        rp_x, rp_y = 500, 72
        rp_w, rp_h = 440, 140
        pygame.draw.rect(self.screen, PANEL_BG, (rp_x, rp_y, rp_w, rp_h), border_radius=8)
        self.screen.blit(self.font_btn.render("YOUR PORTFOLIO", True, GREEN), (rp_x + 10, rp_y + 6))

        # Clip portfolio text so it can't overflow the panel
        clip_rect = pygame.Rect(rp_x, rp_y + 24, rp_w, rp_h - 24)
        self.screen.set_clip(clip_rect)
        py = rp_y + 28
        if self.player.holdings:
            for ticker, shares in sorted(self.player.holdings.items()):
                price = prices.get(ticker, 0)
                val = shares * price
                tag = " SHORT" if shares < 0 else ""
                line = f"{fname(ticker)}: {shares} @ ${price:,.2f} = ${val:,.2f}{tag}"
                color = YELLOW if shares < 0 else WHITE
                self.screen.blit(self.font_small.render(line, True, color), (rp_x + 12, py))
                py += 16
        else:
            self.screen.blit(self.font_small.render("No stocks owned", True, GRAY), (rp_x + 12, py))
        self.screen.set_clip(None)

        # --- Bot Portfolio ---
        ap_x, ap_y = 500, 218
        ap_w, ap_h = 440, 160
        pygame.draw.rect(self.screen, PANEL_BG, (ap_x, ap_y, ap_w, ap_h), border_radius=8)
        self.screen.blit(self.font_btn.render("BOT PORTFOLIO", True, RED), (ap_x + 10, ap_y + 6))

        # Clip bot portfolio text
        clip_rect2 = pygame.Rect(ap_x, ap_y + 24, ap_w, ap_h - 24)
        self.screen.set_clip(clip_rect2)
        ay = ap_y + 28
        if self.bot.holdings:
            for ticker, shares in sorted(self.bot.holdings.items()):
                price = prices.get(ticker, 0)
                val = shares * price
                line = f"{fname(ticker)}: {shares} @ ${price:,.2f} = ${val:,.2f}"
                self.screen.blit(self.font_small.render(line, True, WHITE), (ap_x + 12, ay))
                ay += 16
        else:
            self.screen.blit(self.font_small.render("No stocks owned", True, GRAY), (ap_x + 12, ay))
        self.screen.set_clip(None)

        # Bot message
        if self.bot_message and pygame.time.get_ticks() - self.bot_msg_timer < 3000:
            ai_msg = self.font_small.render(self.bot_message, True, YELLOW)
            self.screen.blit(ai_msg, (ap_x + 12, ap_y + ap_h + 2))

        # --- Graph Panel ---
        gx, gy = 500, 395
        gw, gh = 440, 210
        pygame.draw.rect(self.screen, PANEL_BG, (gx, gy, gw, gh), border_radius=8)
        self.screen.set_clip(pygame.Rect(gx, gy, gw, gh))

        graph_left = gx + 10
        graph_right = gx + gw - 10
        graph_top = gy + 24
        graph_bottom = gy + gh - 40
        graph_h = graph_bottom - graph_top
        graph_w = graph_right - graph_left
        label_y = gy + gh - 34  # labels row below graph

        def draw_line_graph(data_sets, colors, labels):
            """Draw one or more line graphs. data_sets = list of lists."""
            all_vals = [v for ds in data_sets for v in ds]
            if not all_vals or len(all_vals) < 2:
                return
            min_val = min(all_vals)
            max_val = max(all_vals)
            val_range = max_val - min_val if max_val != min_val else 1
            for ds, col in zip(data_sets, colors):
                if len(ds) < 2:
                    continue
                n = len(ds)
                pts = []
                for i, val in enumerate(ds):
                    x = graph_left + int(i / (n - 1) * graph_w)
                    y = graph_bottom - int(((val - min_val) / val_range) * graph_h)
                    pts.append((x, y))
                pygame.draw.lines(self.screen, col, False, pts, 2)
            # Labels below the graph, spread evenly
            lx = gx + 10
            for label, col in zip(labels, colors):
                surf = self.font_small.render(label, True, col)
                self.screen.blit(surf, (lx, label_y))
                lx += surf.get_width() + 10

        if self.selected_stock:
            # Show selected stock's full price history
            t = self.selected_stock
            stock_hist = []
            for r in range(0, self.round_num + 1):
                stock_hist.append(self.prices_list[r].get(t, 0))

            # Filter out leading zeros (stock didn't exist yet)
            nonzero_hist = [p for p in stock_hist if p > 0]

            title_text = f"{fname(t)} - All History"
            self.screen.blit(self.font_btn.render(title_text, True, LIGHT_BLUE), (gx + 10, gy + 4))

            if len(stock_hist) >= 2 and any(v > 0 for v in stock_hist):
                draw_line_graph([stock_hist], [YELLOW], [f"${stock_hist[-1]:,.2f}"])

                # --- Technical Indicators on second label row ---
                ind_y = label_y + 16
                if len(nonzero_hist) >= 26:
                    sma = calcSimpleMovingAvg(nonzero_hist, 12)
                    ema = calcExpMovingAvg(nonzero_hist, 12)
                    macd = calcMACD(nonzero_hist)
                    rsi = calcRSI(nonzero_hist)

                    cur_price = nonzero_hist[-1]
                    sma_color = GREEN if cur_price > sma else RED
                    macd_color = GREEN if macd > 0 else RED
                    if rsi > 70:
                        rsi_color = RED
                    elif rsi < 30:
                        rsi_color = GREEN
                    else:
                        rsi_color = GRAY

                    self.screen.blit(self.font_small.render(f"SMA12: ${sma:,.0f}", True, sma_color), (gx + 10, ind_y))
                    self.screen.blit(self.font_small.render(f"EMA12: ${ema:,.0f}", True, sma_color), (gx + 120, ind_y))
                    self.screen.blit(self.font_small.render(f"MACD: {macd:+.1f}", True, macd_color), (gx + 230, ind_y))
                    self.screen.blit(self.font_small.render(f"RSI: {rsi:.0f}", True, rsi_color), (gx + 340, ind_y))
                elif len(nonzero_hist) >= 2:
                    self.screen.blit(self.font_small.render("Need 26+ months for indicators", True, GRAY), (gx + 10, ind_y))
            else:
                self.screen.blit(self.font_small.render("No price history yet", True, GRAY), (gx + 12, gy + 80))
        else:
            # Show You vs Bot vs benchmarks performance graph
            self.screen.blit(self.font_btn.render("PERFORMANCE", True, LIGHT_BLUE), (gx + 10, gy + 4))
            p_hist = self.player_history + [self.player.portfolio_value(prices)]
            a_hist = self.bot_history + [self.bot.portfolio_value(prices)]

            if len(p_hist) >= 2:
                data_sets = [p_hist, a_hist]
                colors = [GREEN, RED]
                labels = [f"You: ${p_hist[-1]:,.0f}", f"Bot: ${a_hist[-1]:,.0f}"]

                # Add benchmark lines (SPY, BRK-B) normalized to $10k
                BENCH_COLORS = [(100, 180, 255), (255, 165, 0)]  # light blue, orange
                BENCH_LABELS = ["S&P500", "Buffett"]
                for idx, bm in enumerate(BENCHMARKS):
                    if bm in self.benchmark_prices:
                        bm_prices = self.benchmark_prices[bm]
                        start_r = self.game_start_round
                        start_price = bm_prices[start_r] if start_r < len(bm_prices) and bm_prices[start_r] > 0 else 0
                        if start_price > 0:
                            # Build benchmark value history from game start to current round
                            bm_hist = []
                            for r in range(start_r, self.round_num + 1):
                                if r < len(bm_prices) and bm_prices[r] > 0:
                                    bm_hist.append(STARTING_CASH * bm_prices[r] / start_price)
                                elif bm_hist:
                                    bm_hist.append(bm_hist[-1])
                            if len(bm_hist) == len(p_hist):
                                data_sets.append(bm_hist)
                                colors.append(BENCH_COLORS[idx])
                                labels.append(f"{BENCH_LABELS[idx]}: ${bm_hist[-1]:,.0f}")

                # Draw $10k baseline
                all_vals = [v for ds in data_sets for v in ds]
                min_val = min(all_vals)
                max_val = max(all_vals)
                val_range = max_val - min_val if max_val != min_val else 1
                baseline_y = graph_bottom - int(((STARTING_CASH - min_val) / val_range) * graph_h)
                baseline_y = max(graph_top, min(graph_bottom, baseline_y))
                pygame.draw.line(self.screen, GRAY, (graph_left, baseline_y), (graph_right, baseline_y), 1)

                draw_line_graph(data_sets, colors, labels)
            else:
                self.screen.blit(self.font_small.render("Graph appears after first turn", True, GRAY), (gx + 12, gy + 80))

        self.screen.set_clip(None)

        # --- Buttons ---
        btn_y = HEIGHT - 65
        has_selection = self.selected_stock is not None
        can_buy = has_selection and self.selected_stock in prices and prices[self.selected_stock] <= self.player.cash
        can_sell = has_selection and self.player.holdings.get(self.selected_stock, 0) > 0
        is_player_turn = self.state == PLAYER_TURN

        can_buy10 = has_selection and self.selected_stock in prices and prices[self.selected_stock] * 10 <= self.player.cash

        self.buy_btn = self.draw_button("BUY", 15, btn_y, 70, 40, can_buy and is_player_turn)
        self.buy10_btn = self.draw_button("BUY 10", 90, btn_y, 70, 40, can_buy10 and is_player_turn)
        self.sell_btn = self.draw_button("SELL", 165, btn_y, 70, 40, can_sell and is_player_turn)
        self.short_btn = self.draw_button("SHORT", 240, btn_y, 70, 40, has_selection and is_player_turn)
        self.end_btn = self.draw_button("END TURN", 325, btn_y, 95, 40, is_player_turn)
        self.skip_btn = self.draw_button("SKIP YR", 425, btn_y, 85, 40, is_player_turn)
        self.quit_btn = self.draw_button("QUIT", WIDTH - 115, btn_y, 100, 40, True)

        # Selected stock info
        if self.selected_stock and self.selected_stock in prices:
            sel_price = prices[self.selected_stock]
            owned = self.player.holdings.get(self.selected_stock, 0)
            if owned < 0:
                own_str = f"SHORT {abs(owned)}"
            else:
                own_str = str(owned)
            sel_text = f"{fname(self.selected_stock)} ${sel_price:,.2f} | Own: {own_str}"
            self.screen.blit(self.font_med.render(sel_text, True, YELLOW), (530, btn_y + 10))

        # Status message
        msg = self.font_small.render(self.message, True, LIGHT_BLUE)
        self.screen.blit(msg, (15, HEIGHT - 22))

    def handle_click(self, pos):
        if self.state == GAME_OVER:
            self.reset()
            return

        if self.state != PLAYER_TURN:
            return

        prices = self.current_prices()

        # Check stock list clicks
        for ticker, rect in self.stock_rects.items():
            if rect.collidepoint(pos):
                self.selected_stock = ticker
                return

        # Buy button (1 share)
        if self.buy_btn.collidepoint(pos) and self.selected_stock:
            price = prices.get(self.selected_stock, 0)
            if self.player.buy(self.selected_stock, price):
                self.message = f"Bought 1 share of {fname(self.selected_stock)} for ${price:,.2f}"
            else:
                self.message = "Not enough cash!"
            return

        # Buy 10 button
        if self.buy10_btn.collidepoint(pos) and self.selected_stock:
            price = prices.get(self.selected_stock, 0)
            total_cost = price * 10
            if self.player.cash >= total_cost:
                for _ in range(10):
                    self.player.buy(self.selected_stock, price)
                self.message = f"Bought 10 shares of {fname(self.selected_stock)} for ${total_cost:,.2f}"
            else:
                self.message = f"Need ${total_cost:,.2f} to buy 10 — you have ${self.player.cash:,.2f}"
            return

        # Sell button
        if self.sell_btn.collidepoint(pos) and self.selected_stock:
            price = prices.get(self.selected_stock, 0)
            if self.player.sell(self.selected_stock, price):
                self.message = f"Sold 1 share of {fname(self.selected_stock)} for ${price:,.2f}"
            else:
                self.message = "You don't own that stock!"
            return

        # Short button
        if self.short_btn.collidepoint(pos) and self.selected_stock:
            price = prices.get(self.selected_stock, 0)
            if price > 0:
                self.player.short(self.selected_stock, price)
                self.message = f"Shorted {fname(self.selected_stock)} at ${price:,.2f} — buy back to close"
            return

        # End turn (advance 1 month)
        if self.end_btn.collidepoint(pos):
            self.state = AI_TURN
            self.bot_take_turn()
            self.advance_round()
            return

        # Skip year (advance 12 months — Bot rebalances each month)
        if self.skip_btn.collidepoint(pos):
            months_to_skip = min(12, len(self.prices_list) - self.round_num - 1)
            if months_to_skip > 0:
                pre_skip_round = self.round_num
                for _ in range(months_to_skip):
                    self.bot_take_turn()
                    self.record_history()
                    self.round_num += 1
                if self.round_num >= len(self.prices_list):
                    self.state = GAME_OVER
                else:
                    self.selected_stock = None
                    self.change_ref_round = pre_skip_round
                    self.change_label = "YR CHG"
                    self.message = f"Skipped {months_to_skip} months — bot rebalanced each month"
            else:
                self.message = "No more months to skip!"
            return

        # Quit
        if self.quit_btn.collidepoint(pos):
            self.state = GAME_OVER
            return

    def reset(self):
        self.player = Player("You")
        self.bot = Player("Bot")
        self.pick_game_tickers()  # new random 25 tickers each game
        self.round_num = self.game_start_round
        self.selected_stock = None
        self.scroll_offset = 0
        self.player_history = []
        self.bot_history = []
        self.change_ref_round = None
        self.change_label = "CHG"
        self.message = "Click a stock, then BUY or SELL. Click END TURN when done."
        self.bot_message = ""
        self.state = PLAYER_TURN

    def run(self):
        # Show loading screen
        self.draw_loading()
        pygame.display.flip()

        # Load data (blocking)
        if not self.load_data():
            # Show error, wait for quit
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        pygame.quit()
                        sys.exit()
                self.draw_loading()
                pygame.display.flip()
                self.clock.tick(FPS)

        # Main loop
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if self.state == GAME_OVER:
                            pygame.quit()
                            sys.exit()
                        else:
                            self.state = GAME_OVER
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self.handle_click(event.pos)
                    elif event.button == 4:  # scroll up
                        self.scroll_offset = max(0, self.scroll_offset - 1)
                    elif event.button == 5:  # scroll down
                        max_scroll = max(0, len(self.tickers) - 17)
                        self.scroll_offset = min(max_scroll, self.scroll_offset + 1)

            # Drawing
            if self.state == LOADING:
                self.draw_loading()
            elif self.state == GAME_OVER:
                self.draw_game_over()
            else:
                self.draw_game()

            pygame.display.flip()
            self.clock.tick(FPS)


if __name__ == "__main__":
    game = StockGame()
    game.run()
