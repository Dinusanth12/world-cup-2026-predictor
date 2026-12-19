"""
Data Sources Guide and API Key Requirements

RECOMMENDATION: Use only free/freemium sources. No paid APIs needed for MVP.

=== TIER 1: FREE (NO KEY REQUIRED) ===

1. **football-data.org**
   - Free tier: 10 requests/min
   - Does NOT require API key (just set User-Agent header)
   - Best for: Recent matches, fixtures, standings
   - Coverage: Premier League, La Liga, Bundesliga, Serie A, Ligue 1, national teams
   - Endpoint: https://api.football-data.org/v4
   - Docs: https://www.football-data.org/client/register (register for free to get headers)
   
   Example:
   ```
   curl -H "X-Auth-Token: YOUR_TOKEN" \
     https://api.football-data.org/v4/matches?status=FINISHED
   ```

2. **ClubElo.com**
   - Free, no auth
   - Best for: Club Elo ratings (updated after each match)
   - Coverage: All professional clubs worldwide
   - Data: CSV download or scrape HTML
   - URL: https://www.clubelo.com/data or https://www.clubelo.com/
   
   Example:
   ```
   # Download CSV
   https://www.clubelo.com/data
   
   # Or scrape latest from HTML (Club,Country,Level,Elo,From,To)
   ```

3. **World Football Elo Ratings**
   - Free, no auth
   - Best for: National team Elo ratings
   - Coverage: All national teams, updated after matches
   - URL: https://eloratings.net/
   
   Example:
   ```
   # Scrape rankings table from:
   https://eloratings.net/
   ```

4. **Transfermarkt** (scraping)
   - Free, but REQUIRES scraping (has anti-bot, use delays)
   - Best for: Injury updates, market values, squad composition
   - Coverage: Comprehensive club/national team data
   - WARNING: Aggressively protected; be respectful of rate limits
   
   Example library: BeautifulSoup + time.sleep(random.uniform(2, 5))

=== TIER 2: FREEMIUM (OPTIONAL, WITH KEY) ===

5. **API-Football (api-sports.io)**
   - Free tier: 10 requests/day
   - Paid tiers: 100/1000/10000+ requests/day
   - Best for: Everything (matches, players, injuries, odds, stats)
   - Coverage: Most leagues + some historical odds
   - Requires: Sign up at api-sports.io
   
   API Key setup:
   - Register at https://api-sports.io
   - Free tier gives you 250 requests/month
   - Headers: x-apisports-key: YOUR_KEY
   
   Example:
   ```
   curl -H "x-apisports-key: YOUR_KEY" \
     https://v3.football.api-sports.io/fixtures?league=140&season=2023
   ```

6. **The Odds API** (for CALIBRATION only, not feature input)
   - Free tier: 100 requests/month
   - Paid tiers: 1000+/month
   - Best for: Getting historical odds for backtesting
   - Coverage: Extensive sports betting data
   - Requires: Sign up at the-odds-api.com
   
   Use ONLY for:
   - Backtesting comparison ("how did market odds do?")
   - Calibrating your own predictions
   - NOT as model input (circular reasoning)
   
   API Key setup:
   - Register at https://the-odds-api.com
   - Free tier gives you 100 requests/month
   - Headers: apiKey=YOUR_KEY
   
   Example:
   ```
   curl "https://api.the-odds-api.com/v4/sports/soccer_international_matches/odds" \
     -H "apiKey: YOUR_KEY"
   ```

=== TIER 3: ODDS CALCULATION (NO API NEEDED) ===

**BEST PRACTICE: Calculate your own odds from model probabilities**

Your model outputs:
  p_home_win = 0.45
  p_draw = 0.25
  p_away_win = 0.30

Convert to American odds (for display/comparison):
  home_win_odds = -100 * 0.45 / (1 - 0.45) ≈ -81.82 (bet $81.82 to win $100)
  draw_odds = 100 * (1 - 0.25) / 0.25 = 300 (bet $100 to win $300)
  away_win_odds = 100 * (1 - 0.30) / 0.30 ≈ +233.33 (bet $100 to win $233.33)

Or decimal odds (more common in Europe):
  home_win_odds = 1 / 0.45 ≈ 2.22
  draw_odds = 1 / 0.25 = 4.0
  away_win_odds = 1 / 0.30 ≈ 3.33

See odds_utils.py for conversion functions.

=== SETUP FOR THIS PROJECT ===

REQUIRED (Free, no cost):
  1. football-data.org token (free registration)
  2. ClubElo (free, automatic)
  3. World Football Elo (free, automatic)

OPTIONAL (Free tier sufficient for MVP):
  - API-Football (10 req/day free tier)
  - The Odds API (100 req/month, for backtesting only)

NOT NEEDED:
  - LLM for odds calculation (just use odds_utils.py functions)
  - Paid APIs (free tiers are sufficient for learning)
  - Paid injury scrapers (Transfermarkt is free, just needs polite scraping)

=== .env SETUP ===

Minimal required:
```
# Required - get free from football-data.org
FOOTBALL_DATA_TOKEN=YOUR_TOKEN

# Optional but recommended - for backtesting
API_FOOTBALL_KEY=YOUR_KEY (if using api-sports.io free tier)
THE_ODDS_API_KEY=YOUR_KEY (if doing calibration work)

# Optional - for LLM interpretation layer ONLY
OPENAI_API_KEY=YOUR_KEY (if using GPT for narrative, not required for MVP)
```

No LLM needed for:
- Prediction calculation ✓
- Odds conversion ✓
- Probability calibration ✓
- Model backtesting ✓

LLM useful for:
- Human-readable match narratives ✓
- Explaining key drivers to non-technical users ✓
- (But completely optional — can output raw JSON instead)
"""
