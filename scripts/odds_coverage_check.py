"""Check odds coverage vs WC fixtures and multi-bookmaker spread."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.odds import market_lines, _fetch_all_odds, bookmaker_snapshot, odds_coverage
from ingestion.worldcup import WorldCupFetcher


def main() -> None:
    events = _fetch_all_odds()
    print(f"Cache/API events: {len(events)}")
    if events:
        bks = {bk.get("key") for e in events for bk in e.get("bookmakers", [])}
        print(f"Unique bookmakers: {len(bks)}")

    wc = WorldCupFetcher()
    fixtures = wc.all_fixtures(finished_only=False)
    report = odds_coverage(fixtures)
    print(f"WC fixtures: {report['n_fixtures']} | with odds: {report['n_with_odds']} | missing: {report['n_missing']}")
    for m in report["missing"]:
        print(f"  MISSING: {m['home']} vs {m['away']}")

    for s in report["matched"][:2]:
        h, a = s["home"], s["away"]
        ml = market_lines(h, a)
        snap = bookmaker_snapshot(h, a)
        print(f"\n{h} vs {a} — {s['n_books']} books")
        if ml:
            print(
                f"  1X2 avg {ml['decimal_home']:.2f}/{ml['decimal_draw']:.2f}/{ml['decimal_away']:.2f}  "
                f"best {ml.get('best_decimal_home', 0):.2f} @ {ml.get('best_book_home')}"
            )
        if snap and snap.get("totals"):
            t = snap["totals"][0]
            print(f"  Totals sample ({t['bookmaker']}): O {t['decimal_over']:.2f} U {t['decimal_under']:.2f}")


if __name__ == "__main__":
    main()
