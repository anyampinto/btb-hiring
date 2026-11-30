"""Build the spec's sector table (Section 3, "Sectors simulated").

Pulls each sector's inputs from the BLS and BEA APIs and derives w, s, and
sigma_bad. Codes and constants live in config.py.

    BEA_API_KEY=... python3 pull_sector_inputs.py

Sources, by column:
    NJ median wage   BLS OEWS, NJ, median hourly wage of the entry-level job
    benefit load     BLS ECEC, total compensation / wages and salaries per hour
    weekly hours     BLS CES, national average weekly hours, all employees
    omega            BEA Regional, NJ compensation (SAGDP4) / GDP (SAGDP2)
    quit rate        BLS JOLTS, national monthly quits rate, averaged over the year
    fire rate        BLS JOLTS, national monthly layoffs and discharges rate, averaged
                     over the year (an upper bound on firings; spec v4)
    time to fill     BLS JOLTS, national openings / hires, averaged over the year
"""

import os

import pandas as pd
import requests

import config

BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
BEA_URL = "https://apps.bea.gov/api/data"


# --- BLS series IDs (formats from https://www.bls.gov/help/hlpforma.htm) ------

def oews_median_wage_id(soc_code):
    # OEU + S (state) + area (state FIPS + 00000) + all industries + occupation + 08 (median hourly)
    return f"OEUS{config.NJ_STATE_CODE}00000000000{soc_code}08"


def ces_weekly_hours_id(industry):
    # CEU + industry + 02 (average weekly hours of all employees)
    return f"CEU{industry}02"


def jolts_id(industry, element):
    # JTU + industry + all states, areas, size classes + element (QUR, LDR, JOL, HIL)
    return f"JTU{industry}000000000{element}"


def ecec_id(owner, industry, estimate):
    # CMU + owner + estimate (01 total compensation, 02 wages and salaries) + industry + all occupations + D (dollars per hour)
    return f"CMU{owner}{estimate}{industry}0000D"


def series_ids(sector):
    return {
        "wage": oews_median_wage_id(sector["soc_code"]),
        "hours": ces_weekly_hours_id(sector["ces_industry"]),
        "quits": jolts_id(sector["jolts_industry"], "QUR"),
        "fires": jolts_id(sector["jolts_industry"], "LDR"),
        "openings": jolts_id(sector["jolts_industry"], "JOL"),
        "hires": jolts_id(sector["jolts_industry"], "HIL"),
        "comp": ecec_id(sector["ecec_owner"], sector["ecec_industry"], "01"),
        "pay": ecec_id(sector["ecec_owner"], sector["ecec_industry"], "02"),
    }


# --- Fetching -------------------------------------------------------------------

def fetch_bls(ids):
    """Return {series_id: DataFrame with year, period, value}."""
    response = requests.post(
        BLS_URL,
        json={"seriesid": ids, "startyear": str(config.DATA_YEAR), "endyear": str(config.ECEC_YEAR)},
        timeout=60,
    ).json()
    if response["status"] != "REQUEST_SUCCEEDED":
        raise RuntimeError(f"BLS request failed: {response.get('message')}")

    series = {}
    for s in response["Results"]["series"]:
        if not s["data"]:
            raise RuntimeError(f"BLS returned no data for {s['seriesID']}")
        df = pd.DataFrame(s["data"])[["year", "period", "value"]]
        df["year"] = df["year"].astype(int)
        df["value"] = df["value"].astype(float)
        series[s["seriesID"]] = df
    return series


def annual_mean(df):
    """Average of the 12 monthly values in DATA_YEAR."""
    months = df[(df["year"] == config.DATA_YEAR) & df["period"].str.match(r"M(0[1-9]|1[0-2])")]
    if len(months) != 12:
        raise RuntimeError(f"Expected 12 months of {config.DATA_YEAR} data, got {len(months)}")
    return months["value"].mean()


def single_value(df, year, period=None):
    rows = df[df["year"] == year]
    if period is not None:
        rows = rows[rows["period"] == period]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one value for {year} {period}, got {len(rows)}")
    return rows["value"].iloc[0]


def fetch_bea(table, line_code):
    """One NJ value from a BEA Regional table, in dollars."""
    key = os.environ.get("BEA_API_KEY")
    if not key:
        raise RuntimeError("Set BEA_API_KEY (free at https://apps.bea.gov/API/signup/)")
    params = {
        "UserID": key,
        "method": "GetData",
        "datasetname": "Regional",
        "TableName": table,
        "LineCode": line_code,
        "GeoFips": f"{config.NJ_STATE_CODE}000",
        "Year": config.DATA_YEAR,
        "ResultFormat": "JSON",
    }
    results = requests.get(BEA_URL, params=params, timeout=60).json()["BEAAPI"]["Results"]
    if "Error" in results:
        raise RuntimeError(f"BEA request failed: {results['Error']}")
    row = results["Data"][0]
    return float(row["DataValue"].replace(",", "")) * 10 ** int(row["UNIT_MULT"])


# --- Table ----------------------------------------------------------------------

def sector_row(sector, bls):
    ids = series_ids(sector)
    wage = single_value(bls[ids["wage"]], config.DATA_YEAR)
    benefit_load = (single_value(bls[ids["comp"]], config.ECEC_YEAR, config.ECEC_QUARTER)
                    / single_value(bls[ids["pay"]], config.ECEC_YEAR, config.ECEC_QUARTER))
    weekly_hours = annual_mean(bls[ids["hours"]])
    omega = (fetch_bea("SAGDP4", sector["bea_line_code"])
             / fetch_bea("SAGDP2", sector["bea_line_code"]))
    perf_bad = config.PERF_BAD[sector["complexity"]]

    w = wage * benefit_load * weekly_hours / config.DAYS_PER_WEEK
    return {
        "sector": sector["sector"],
        "job": sector["job"],
        "nj_median_wage": wage,
        "benefit_load": benefit_load,
        "weekly_hours": weekly_hours,
        "w_per_day": w,
        "omega": omega,
        "s_per_day": w * (1 - omega) / omega,
        "perf_bad": perf_bad,
        "sigma_bad": (perf_bad - omega) / (1 - omega),
        "quit_rate_monthly": annual_mean(bls[ids["quits"]]) / 100,
        "fire_rate_monthly": annual_mean(bls[ids["fires"]]) / 100,
        "time_to_fill_days": annual_mean(bls[ids["openings"]]) / annual_mean(bls[ids["hires"]]) * config.DAYS_PER_MONTH,
    }


def main():
    all_ids = [i for sector in config.SECTORS for i in series_ids(sector).values()]
    bls = fetch_bls(all_ids)
    table = pd.DataFrame([sector_row(sector, bls) for sector in config.SECTORS])

    os.makedirs(os.path.dirname(config.SECTOR_OUTPUT_PATH), exist_ok=True)
    table.to_csv(config.SECTOR_OUTPUT_PATH, index=False)
    print(table.round(4).to_string(index=False))
    print(f"\nWrote {config.SECTOR_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
