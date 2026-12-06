"""Verify the bundled frozen data or reconstruct it from the documented source snapshots."""
import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
STAGE_DATA = [ROOT / "Revision_Stage3_EqWeight/stage3_eqweight_hpc/data",
              ROOT / "Stage5_Rolling_Probabilistic_Forecasting/official_code_and_config/data"]
METADATA = json.loads((ROOT / "data/source_checksums.json").read_text(encoding="utf-8"))


def check(data, expected, name):
    actual = sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: expected SHA-256 {expected}, got {actual}")
    return data


def load(raw_dir, fetch):
    results = {}
    for name, source in METADATA["raw"].items():
        path = raw_dir / name
        if not path.is_file() and fetch:
            with urlopen(source["url"], timeout=30) as response:
                data = check(response.read(), source["sha256"], name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        content = check(path.read_bytes(), source["sha256"], name)
        results[name] = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    return results


def freeze(values, first, last):
    begin, end = date.fromisoformat(first), date.fromisoformat(last)
    calendar = ((begin + timedelta(days=i)).isoformat() for i in range((end-begin).days+1))
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("date","t_day","I","R"))
    for index, day in enumerate(calendar):
        writer.writerow((day,index,*values[day]))
    return buf.getvalue().encode("utf-8")


def rebuild(raw):
    italy = {r["data"][:10]:(int(r["totale_positivi"]),int(r["dimessi_guariti"])+int(r["deceduti"]))
             for r in raw["dpc-italy.csv"]}
    deaths = {r["date"]:int(r["deaths_new"]) for r in raw["deaths_malaysia.csv"]
              if "2020-03-17" <= r["date"] <= "2021-02-23"}
    malaysia = {}
    total=0
    for row in sorted(raw["cases_malaysia.csv"],key=lambda r:r["date"]):
        day=row["date"]
        if day > "2021-02-23":
            break
        total += int(row["cases_recovered"]) + (deaths[day] if day >= "2020-03-17" else 0)
        malaysia[day] = (int(row["cases_active"]),total)
    return {"italy_IR_98days.csv":freeze(italy,"2020-02-24","2020-05-31"),
            "malaysia_IR_176days.csv":freeze(malaysia,"2020-09-01","2021-02-23")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir",type=Path,help="Directory containing the source CSVs")
    parser.add_argument("--download",action="store_true",help="Fetch any missing source CSVs from the official URLs")
    parser.add_argument("--output",type=Path,help="Write verified reconstructed data to a separate directory")
    opts=parser.parse_args()
    if (opts.download or opts.output) and opts.raw_dir is None:
        parser.error("--download and --output require --raw-dir")
    built=rebuild(load(opts.raw_dir,opts.download)) if opts.raw_dir else None
    for name, expected in METADATA["frozen"].items():
        for folder in STAGE_DATA:
            check((folder/name).read_bytes(),expected,name)
        if built is not None:
            data=check(built[name],expected,name)
            if opts.output is not None:
                opts.output.mkdir(parents=True,exist_ok=True)
                path=opts.output/name
                if path.exists():
                    check(path.read_bytes(),expected,name)
                else:
                    with path.open("xb") as stream:
                        stream.write(data)
        state="bundle plus rebuilt source" if built is not None else "bundle"
        print(f"{name}: verified {state} SHA-256 {expected}")

if __name__ == "__main__":
    main()
