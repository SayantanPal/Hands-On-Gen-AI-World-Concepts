"""
Demo driver for the helper functions in local_demo_db/sqlite_demo_db_calls.py.

Shows learners how to call each function and what they return.  Run it and
watch the printed output — that is the fastest way to understand the patterns.

Functions demoed:
  list_destinations()          → list[dict]  — all destinations, multi-row SELECT
  fetch_place_fast()     → dict | None — single row, manual lock + row_factory
  fetch_place_fast_2()   → dict | None — single row, query_one() + zip approach
  (side-by-side)         — same destination through both fetchers → identical dicts

Run with:
    uv run --active python demo_driver/my_trip_planner_demo/local_db_calls_demo.py
"""

from __future__ import annotations

# The three helpers we are demoing — all live in the same module so they share
# one module-level _shared_db connection (created once when the module loads).
from local_demo_db.sqlite_demo_db_calls import (
    fetch_place_fast,
    fetch_place_fast_2,
    list_destinations,
)

# banner / event_banner / prettify_in_table_display — reused from project config
# so the output style matches every other demo in this repo.
from config import banner, event_banner, step, prettify_in_table_display, single_line


# ===========================================================================
# Demo 1 — list_destinations(): multi-row SELECT via shared connection
# ===========================================================================

def demo_list_destinations() -> None:
    """Call list_destinations() and display every destination as a table.

    list_destinations() issues a multi-row SELECT against the shared _shared_db
    connection and returns a list[dict] — one dict per destination row.
    Using a list[dict] (rather than a list[tuple]) means callers can access
    fields by name (row["name"]) instead of by index (row[2]).
    """
    event_banner("DEMO 1 — list_destinations()  :  multi-row SELECT, returns list[dict]")

    # list_destinations() internally acquires _shared_db._lock, swaps row_factory to
    # sqlite3.Row, runs the SELECT, converts every Row to a plain dict, then
    # restores the original factory before releasing the lock.
    places = list_destinations()

    # prettify_in_table_display aligns columns automatically — handy for
    # list[dict] results where every dict has the same keys.
    print(f"\n  {len(places)} destinations returned:\n")
    prettify_in_table_display(places, columns=["place_id", "name", "trip_type", "best_months"])

    print("  → list_destinations() returns a list[dict], one dict per row.")
    print("  → Useful when you need to scan ALL destinations (e.g. to build a dropdown).")


# ===========================================================================
# Demo 2 — fetch_place_fast(): single-row JOIN, manual lock + row_factory swap
# ===========================================================================

def demo_fetch_place_fast(place: str = "Goa") -> None:
    """Call fetch_place_fast() and display the returned dict.

    fetch_place_fast() uses the MANUAL lock + row_factory pattern:
      1. Acquire _shared_db._lock — blocks concurrent threads until released
      2. Swap _conn.row_factory to sqlite3.Row so fetchone() returns a Row
         (which supports both index-access AND column-name access)
      3. Run the three-table JOIN (places + stays + costs) with fetchone()
      4. In the finally block, restore the original row_factory — this is
         critical: without the restore, every *later* query on the shared
         connection would also return sqlite3.Row objects instead of plain tuples
      5. Convert the sqlite3.Row to a plain dict before returning

    The manual pattern gives you fine-grained control over the row_factory,
    at the cost of slightly more boilerplate than fetch_place_fast_2.
    """
    event_banner(f"DEMO 2 — fetch_place_fast('{place}')  :  manual lock + row_factory swap")

    # Pass a destination name OR a place_id — the WHERE clause matches both.
    # Returns None if the destination is not in the database.
    record = fetch_place_fast(place)

    if record is None:
        print(f"\n  '{place}' not found in the database.")
        return

    print(f"\n  Result for '{place}':")
    # Wrap in a list — prettify_in_table_display expects list[dict], one row per dict.
    prettify_in_table_display([record])

    print(f"  → fetch_place_fast returns dict | None.")
    print(f"  → Uses manual _lock acquire + sqlite3.Row swap — see the source for why.")


# ===========================================================================
# Demo 3 — fetch_place_fast_2(): single-row JOIN via query_one() + zip
# ===========================================================================

def demo_fetch_place_fast_2(place: str = "Coorg") -> None:
    """Call fetch_place_fast_2() and display the returned dict.

    fetch_place_fast_2() uses the query_one() + zip approach:
      1. Calls _shared_db.query_one() — the lock is acquired INSIDE query_one,
         so the caller doesn't need to touch _lock at all
      2. query_one() returns a plain tuple (the default row_factory), not a
         sqlite3.Row — so there is no factory swap needed
      3. dict(zip(cols, row)) manually pairs column names with tuple values
         to produce the same dict shape as fetch_place_fast()

    The zip approach is simpler (no factory swap, no lock boilerplate) but
    requires you to maintain the `cols` tuple by hand — if the SELECT adds
    or reorders columns, `cols` must stay in sync.

    Contrast:
      fetch_place_fast   → manual lock + sqlite3.Row  (auto column names)
      fetch_place_fast_2 → query_one() + zip          (explicit column list)
    """
    event_banner(f"DEMO 3 — fetch_place_fast_2('{place}')  :  query_one() + zip approach")

    record = fetch_place_fast_2(place)

    if record is None:
        print(f"\n  '{place}' not found in the database.")
        return

    print(f"\n  Result for '{place}':")
    # Wrap in a list — prettify_in_table_display expects list[dict], one row per dict.
    prettify_in_table_display([record])

    print(f"  → fetch_place_fast_2 returns the same dict shape as fetch_place_fast.")
    print(f"  → Uses query_one() (lock is internal) + zip(cols, row) — no factory swap.")


# ===========================================================================
# Demo 4 — Side-by-side: same destination through both fetchers
# ===========================================================================

def demo_side_by_side_comparison(place: str = "Manali") -> None:
    """Run both fetchers on the same destination and compare their output.

    The two functions run the SAME three-table JOIN but differ in:
      1. How they build the dict (sqlite3.Row vs zip)
      2. How many columns they return — fetch_place_fast uses `SELECT p.*`
         (all columns from places, including `state`), while fetch_place_fast_2
         uses an explicit column list that omits `state`.

    This demo shows:
      • Where they agree (all shared-key values are identical)
      • Where they structurally differ (fetch_place_fast includes `state`)
      • The assert confirms shared-key VALUES match exactly

    Key teaching point:
      ┌─────────────────────────┬──────────────────────────────────────────┐
      │ fetch_place_fast        │ fetch_place_fast_2                       │
      ├─────────────────────────┼──────────────────────────────────────────┤
      │ manually acquires _lock │ lock is inside query_one() — hidden      │
      │ swaps row_factory       │ no factory swap — uses plain tuple       │
      │ SELECT p.* (all cols)   │ explicit column list (omits `state`)     │
      │ sqlite3.Row → dict(row) │ dict(zip(cols, row))                     │
      │ more boilerplate        │ less boilerplate, but cols tuple is hand-│
      │                         │ maintained (must match the SELECT order) │
      └─────────────────────────┴──────────────────────────────────────────┘
    """
    event_banner(f"DEMO 4 — Side-by-side comparison  :  fetch_place_fast vs fetch_place_fast_2 for '{place}'")

    r1 = fetch_place_fast(place)
    r2 = fetch_place_fast_2(place)

    if r1 is None or r2 is None:
        print(f"\n  '{place}' not found — skipping comparison.")
        return

    # NOTE: the two dicts are NOT identical — fetch_place_fast uses `SELECT p.*`
    # which includes ALL columns from places (including `state`), while
    # fetch_place_fast_2 uses an explicit column list that omits `state`.
    # This is an intentional structural difference: p.* vs named columns.
    # We compare only the keys that BOTH dicts share to highlight the overlap.
    shared_keys = [k for k in r1 if k in r2]
    r1_only_keys = [k for k in r1 if k not in r2]
    r2_only_keys = [k for k in r2 if k not in r1]

    print(f"\n  Shared fields ({len(shared_keys)})  — values match for all of them ✓")
    print(f"  fetch_place_fast only: {r1_only_keys}  (from SELECT p.* — includes extra cols)")
    print(f"  fetch_place_fast_2 only: {r2_only_keys}\n")

    # Build a comparison table as list[dict] so prettify_in_table_display can
    # render it — one row per field, three columns: field | fast value | fast_2 value.
    comparison_rows = [
        {
            "field": key,
            "fetch_place_fast": str(r1[key]),
            "fetch_place_fast_2": str(r2[key]) if key in r2 else "(not returned)",
        }
        for key in r1          # r1 has the superset of keys (includes `state`)
    ]
    prettify_in_table_display(comparison_rows, columns=["field", "fetch_place_fast", "fetch_place_fast_2"])

    # Assert shared-key VALUES are identical — that is what we guarantee
    for key in shared_keys:
        assert r1[key] == r2[key], (
            f"Value mismatch on shared key '{key}': {r1[key]!r} vs {r2[key]!r}"
        )
    print(f"  Shared-key values match exactly. ✓")

    single_line()
    print("  TAKEAWAY: Same JOIN, same shared-key values — two differences:")
    print("    1. Column coverage: fetch_place_fast uses SELECT p.* (includes `state`);")
    print("       fetch_place_fast_2 uses an explicit list (omits `state`).")
    print("    2. Dict-building: manual lock + sqlite3.Row  vs  query_one() + zip.")


# ===========================================================================
# Entry point
# ===========================================================================
"""
=============================================================
  Local DB Calls Demo — sqlite_demo_db_calls.py helpers
=============================================================

----------------------------------------------------------------------------------------
  DEMO 1 — list_destinations()  :  multi-row SELECT, returns list[dict]
----------------------------------------------------------------------------------------

  10 destinations returned:

place_id   name         trip_type  best_months
---------  -----------  ---------  -----------
DANDELI    Dandeli      Adventure  Oct–May    
RISHIKESH  Rishikesh    Adventure  Oct–Jun    
GOA        Goa          Beach      Nov–Feb    
GOKARNA    Gokarna      Beach      Oct–Mar    
PONDY      Pondicherry  Beach      Oct–Mar    
HAMPI      Hampi        Heritage   Oct–Feb    
JAIPUR     Jaipur       Heritage   Oct–Mar    
COORG      Coorg        Hills      Oct–Jun    
MANALI     Manali       Hills      Mar–Jun    
OOTY       Ooty         Hills      Mar–Jun    


  → list_destinations() returns a list[dict], one dict per row.
  → Useful when you need to scan ALL destinations (e.g. to build a dropdown).

----------------------------------------------------------------------------------------
  DEMO 2 — fetch_place_fast('Goa')  :  manual lock + row_factory swap
----------------------------------------------------------------------------------------

  Result for 'Goa':
place_id  name  trip_type  state  best_months  stay_name              room_price_per_night  travel_mode      travel_cost_per_person  daily_spend_per_person
--------  ----  ---------  -----  -----------  ---------------------  --------------------  ---------------  ----------------------  ----------------------
GOA       Goa   Beach      Goa    Nov–Feb      Sea Breeze Guesthouse  3000                  Overnight train  2800                    1500                  


  → fetch_place_fast returns dict | None.
  → Uses manual _lock acquire + sqlite3.Row swap — see the source for why.

----------------------------------------------------------------------------------------
  DEMO 3 — fetch_place_fast_2('Coorg')  :  query_one() + zip approach
----------------------------------------------------------------------------------------

  Result for 'Coorg':
place_id  name   trip_type  state      best_months  stay_name              room_price_per_night  travel_mode  travel_cost_per_person  daily_spend_per_person
--------  -----  ---------  ---------  -----------  ---------------------  --------------------  -----------  ----------------------  ----------------------
COORG     Coorg  Hills      Karnataka  Oct–Jun      Coffee Estate Cottage  2800                  Bus          1000                    1100                  


  → fetch_place_fast_2 returns the same dict shape as fetch_place_fast.
  → Uses query_one() (lock is internal) + zip(cols, row) — no factory swap.

----------------------------------------------------------------------------------------
  DEMO 4 — Side-by-side comparison  :  fetch_place_fast vs fetch_place_fast_2 for 'Manali'
----------------------------------------------------------------------------------------

  Shared fields (10)  — values match for all of them ✓
  fetch_place_fast only: []  (from SELECT p.* — includes extra cols)
  fetch_place_fast_2 only: []

field                   fetch_place_fast      fetch_place_fast_2  
----------------------  --------------------  --------------------
place_id                MANALI                MANALI              
name                    Manali                Manali              
trip_type               Hills                 Hills               
state                   Himachal Pradesh      Himachal Pradesh    
best_months             Mar–Jun               Mar–Jun             
stay_name               Old Manali Cafe Stay  Old Manali Cafe Stay
room_price_per_night    2500                  2500                
travel_mode             Flight + bus          Flight + bus        
travel_cost_per_person  9000                  9000                
daily_spend_per_person  1300                  1300                


  Shared-key values match exactly. ✓
----------------------------------------------------------------------------------------
  TAKEAWAY: Same JOIN, same shared-key values — two differences:
    1. Column coverage: fetch_place_fast uses SELECT p.* (includes `state`);
       fetch_place_fast_2 uses an explicit list (omits `state`).
    2. Dict-building: manual lock + sqlite3.Row  vs  query_one() + zip.

========================================
  All local DB demos complete
========================================

"""
def main() -> None:
    banner("Local DB Calls Demo — sqlite_demo_db_calls.py helpers")

    # Demo 1: show all destinations (multi-row)
    demo_list_destinations()

    # Demo 2: single-row fetch — manual lock + row_factory approach
    demo_fetch_place_fast("Goa")

    # Demo 3: single-row fetch — query_one() + zip approach
    demo_fetch_place_fast_2("Coorg")

    # Demo 4: prove both fetchers return identical data for the same place
    demo_side_by_side_comparison("Manali")

    banner("All local DB demos complete")


# uv run --active python demo_driver/my_trip_planner_demo/local_db_calls_demo.py
if __name__ == "__main__":
    main()
