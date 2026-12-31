# FOMC and CPI dates, August 2021 - December 2027

`fomc_cpi_2021_2027.csv` lists the scheduled FOMC decision days and CPI
release days from August 2021 through December 2027: 51 FOMC decision days
and 76 CPI releases. The 2027 dates are included so that the days to the
next event are known at the end of the SPX sample (2026-12-29); the Fed
marks the 2027 meeting dates as tentative. All rows are real dates
(`is_simulated=false`); each row carries its official source URL.

Sources, checked on 2026-12-30:

* FOMC: <https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm>.
  The date is the decision day, the second day of each scheduled meeting.
  The August 22, 2025 notation vote is not a scheduled meeting and is not
  included. All 51 dates match the Fed page.
* CPI: BLS yearly release schedules,
  <https://www.bls.gov/schedule/2021/home.htm> through
  <https://www.bls.gov/schedule/2027/home.htm>. All 76 dates match the BLS
  pages. There was no October 2025 CPI release (2025 lapse in
  appropriations); the September 2025 CPI was released on October 24, 2025.

The rows were taken from `event_filter/data/us_macro_events.csv`, which was
compiled from the same official pages, and re-checked against those pages.
FOMC and CPI schedules are published well in advance, so each date is treated
as known before the sample starts.

`vix_daily_fred.csv` is the CBOE Volatility Index daily close (VIXCLS) from
FRED, <https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS>, retrieved
2026-12-30, columns `observation_date,VIXCLS`, from 1990-01-02.
