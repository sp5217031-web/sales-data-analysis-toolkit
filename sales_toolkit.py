#!/usr/bin/env python3
"""Sales Data Analysis Toolkit.

Reads sales records from CSV, JSON and custom text-log files in a directory,
aggregates them with ``collections``, and writes a formatted text report plus
a JSON summary.

Usage:
    python sales_toolkit.py INPUT_DIR -o OUTPUT_REPORT.txt [--top N]

Supported input files (searched recursively):
    *.csv   header row required; columns may use common aliases
    *.json  a list of objects, or {"sales": [...]}
    *.log   pipe-delimited lines, e.g.
            2024-01-15 10:32:11 | SALE | product=USB Hub | rep=Alice | qty=3 | price=19.99
            (lines starting with '#', blank lines and non-SALE levels are ignored)
    *.txt   treated as the log format above
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Tried in order. Note: "%m/%d/%Y" means US-style month-first dates.
DATE_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d",
                "%m/%d/%Y", "%d-%b-%Y")

# Canonical field name -> accepted aliases in source files.
FIELD_ALIASES = {
    "transaction_id": ("transaction_id", "id", "order_id"),
    "date": ("date", "timestamp", "order_date", "sold_at"),
    "product": ("product", "item", "product_name"),
    "salesperson": ("salesperson", "rep", "seller", "sales_rep"),
    "quantity": ("quantity", "qty", "units"),
    "unit_price": ("unit_price", "price"),
}

RECENT_TRANSACTIONS = 5   # size of the deque used for the "latest sales" section
REPORT_WIDTH = 64


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SaleRecord:
    """A single validated sales transaction."""
    date: datetime
    product: str
    salesperson: str
    quantity: int
    unit_price: float
    transaction_id: str = ""

    @property
    def revenue(self) -> float:
        return self.quantity * self.unit_price

    @property
    def month(self) -> str:
        return self.date.strftime("%Y-%m")


@dataclass
class IngestResult:
    """Everything produced while reading the input directory."""
    records: list = field(default_factory=list)
    errors: list = field(default_factory=list)          # (location, message)
    files_read: Counter = field(default_factory=Counter)  # filename -> records loaded


# --------------------------------------------------------------------------- #
# Parsing and validation
# --------------------------------------------------------------------------- #

def parse_date(text: str) -> datetime:
    """Parse a date string using any of the supported formats."""
    text = str(text).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"unrecognised date {text!r}")


def build_record(raw: dict) -> SaleRecord:
    """Validate a raw mapping (from any source format) and return a SaleRecord.

    Raises ValueError with a readable message when the data is unusable.
    """
    normalised = {str(k).strip().lower(): v for k, v in raw.items() if k is not None}

    values = {}
    for canonical, aliases in FIELD_ALIASES.items():
        values[canonical] = next(
            (normalised[a] for a in aliases
             if a in normalised and str(normalised[a]).strip() != ""),
            None,
        )

    missing = [f for f in ("date", "product", "salesperson", "quantity", "unit_price")
               if values[f] is None]
    if missing:
        raise ValueError(f"missing field(s): {', '.join(missing)}")

    try:
        quantity = int(float(values["quantity"]))
        unit_price = float(str(values["unit_price"]).replace("$", "").replace(",", ""))
    except ValueError as exc:
        raise ValueError(f"non-numeric quantity/price ({exc})") from None
    if quantity <= 0:
        raise ValueError(f"quantity must be positive, got {quantity}")
    if unit_price < 0:
        raise ValueError(f"price must not be negative, got {unit_price}")

    return SaleRecord(
        date=parse_date(values["date"]),
        product=str(values["product"]).strip(),
        salesperson=str(values["salesperson"]).strip(),
        quantity=quantity,
        unit_price=unit_price,
        transaction_id=str(values["transaction_id"] or "").strip(),
    )


# --------------------------------------------------------------------------- #
# File readers: each yields (location, raw_dict_or_exception)
# --------------------------------------------------------------------------- #

def read_csv(path):
    """Yield (location, row) for each CSV row, tracking line numbers for errors."""
    name = os.path.basename(path)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield f"{name}:{reader.line_num}", row


def read_json(path):
    name = os.path.basename(path)
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("sales", [])
    if not isinstance(data, list):
        raise ValueError("expected a list of records or {'sales': [...]}")
    for index, item in enumerate(data, start=1):
        if isinstance(item, dict):
            yield f"{name}[{index}]", item
        else:
            yield f"{name}[{index}]", ValueError("record is not a JSON object")


def read_log(path):
    name = os.path.basename(path)
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                yield f"{name}:{line_no}", ValueError("malformed log line")
                continue
            if parts[1].upper() != "SALE":
                continue  # INFO/WARN/etc. lines are not transactions
            raw = {"date": parts[0]}
            for part in parts[2:]:
                key, sep, value = part.partition("=")
                if sep:
                    raw[key.strip()] = value.strip()
            yield f"{name}:{line_no}", raw


READERS = {".csv": read_csv, ".json": read_json, ".log": read_log, ".txt": read_log}


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #

def ingest_directory(input_dir: str) -> IngestResult:
    """Read every supported file under *input_dir*; never abort on bad data."""
    result = IngestResult()
    seen_ids = set()

    for root, _dirs, files in os.walk(input_dir):
        for filename in sorted(files):
            reader = READERS.get(os.path.splitext(filename)[1].lower())
            if reader is None:
                continue
            path = os.path.join(root, filename)

            try:
                for location, raw in reader(path):
                    try:
                        if isinstance(raw, Exception):
                            raise raw
                        record = build_record(raw)
                        if record.transaction_id:
                            if record.transaction_id in seen_ids:
                                raise ValueError(
                                    f"duplicate transaction id {record.transaction_id!r}")
                            seen_ids.add(record.transaction_id)
                    except ValueError as exc:
                        result.errors.append((location, str(exc)))
                    else:
                        result.records.append(record)
                        result.files_read[filename] += 1
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError,
                    csv.Error) as exc:
                result.errors.append((filename, f"could not read file: {exc}"))

    return result


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #

def month_over_month(monthly_revenue: dict) -> list:
    """Return [{'month', 'revenue', 'growth_pct'}] in chronological order.

    growth_pct is None for the first month or when the previous month had no revenue.
    """
    rows, previous = [], None
    for month in sorted(monthly_revenue):
        revenue = monthly_revenue[month]
        growth = None
        if previous:
            growth = round((revenue - previous) / previous * 100, 2)
        rows.append({"month": month, "revenue": round(revenue, 2), "growth_pct": growth})
        previous = revenue
    return rows


def analyze(records: list, top_n: int = 5) -> dict:
    """Aggregate records into a JSON-serialisable summary dictionary."""
    revenue_by_product = defaultdict(float)
    units_by_product = Counter()
    rep_stats = defaultdict(lambda: {"revenue": 0.0, "orders": 0, "units": 0})
    revenue_by_month = defaultdict(float)
    orders_by_month = Counter()
    recent = deque(maxlen=RECENT_TRANSACTIONS)
    total_revenue = 0.0

    for record in sorted(records, key=lambda r: r.date):
        total_revenue += record.revenue
        revenue_by_product[record.product] += record.revenue
        units_by_product[record.product] += record.quantity

        stats = rep_stats[record.salesperson]
        stats["revenue"] += record.revenue
        stats["orders"] += 1
        stats["units"] += record.quantity

        revenue_by_month[record.month] += record.revenue
        orders_by_month[record.month] += 1
        recent.append(record)

    order_count = len(records)
    top_products = sorted(revenue_by_product.items(), key=lambda kv: kv[1], reverse=True)
    leaderboard = sorted(rep_stats.items(), key=lambda kv: kv[1]["revenue"], reverse=True)
    monthly = month_over_month(revenue_by_month)
    for row in monthly:
        row["orders"] = orders_by_month[row["month"]]

    dates = [r.date for r in records]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "overview": {
            "total_revenue": round(total_revenue, 2),
            "total_orders": order_count,
            "total_units": sum(units_by_product.values()),
            "average_order_value": round(total_revenue / order_count, 2) if order_count else 0.0,
            "first_sale": min(dates).date().isoformat() if dates else None,
            "last_sale": max(dates).date().isoformat() if dates else None,
        },
        "top_products_by_revenue": [
            {"product": name, "revenue": round(rev, 2), "units": units_by_product[name]}
            for name, rev in top_products[:top_n]
        ],
        "top_products_by_units": [
            {"product": name, "units": units} for name, units in units_by_product.most_common(top_n)
        ],
        "salesperson_performance": [
            {"salesperson": name, "revenue": round(s["revenue"], 2),
             "orders": s["orders"], "units": s["units"],
             "share_pct": round(s["revenue"] / total_revenue * 100, 1) if total_revenue else 0.0}
            for name, s in leaderboard
        ],
        "monthly_revenue": monthly,
        "recent_transactions": [
            {"date": r.date.isoformat(sep=" "), "product": r.product,
             "salesperson": r.salesperson, "revenue": round(r.revenue, 2)}
            for r in reversed(recent)
        ],
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def money(value: float) -> str:
    return f"${value:,.2f}"


def format_report(summary: dict, ingest: IngestResult, input_dir: str) -> str:
    """Render the summary as a human-readable text report."""
    rule, thin = "=" * REPORT_WIDTH, "-" * REPORT_WIDTH
    ov = summary["overview"]
    lines = [rule, "SALES PERFORMANCE REPORT".center(REPORT_WIDTH), rule,
             f"Generated : {summary['generated_at']}",
             f"Source    : {os.path.abspath(input_dir)}",
             f"Records   : {ov['total_orders']} loaded, {len(ingest.errors)} skipped", ""]

    lines += ["OVERVIEW", thin,
              f"{'Total revenue':<24}{money(ov['total_revenue']):>20}",
              f"{'Total orders':<24}{ov['total_orders']:>20,}",
              f"{'Units sold':<24}{ov['total_units']:>20,}",
              f"{'Average order value':<24}{money(ov['average_order_value']):>20}",
              f"{'Period':<24}{str(ov['first_sale']) + ' to ' + str(ov['last_sale']):>20}", ""]

    lines += ["TOP PRODUCTS BY REVENUE", thin,
              f"{'#':<4}{'Product':<28}{'Units':>8}{'Revenue':>16}"]
    for rank, row in enumerate(summary["top_products_by_revenue"], start=1):
        lines.append(f"{rank:<4}{row['product'][:27]:<28}{row['units']:>8,}{money(row['revenue']):>16}")
    lines.append("")

    lines += ["SALESPERSON PERFORMANCE", thin,
              f"{'Name':<18}{'Orders':>8}{'Units':>8}{'Revenue':>16}{'Share':>9}"]
    for row in summary["salesperson_performance"]:
        lines.append(f"{row['salesperson'][:17]:<18}{row['orders']:>8,}{row['units']:>8,}"
                     f"{money(row['revenue']):>16}{row['share_pct']:>8.1f}%")
    lines.append("")

    lines += ["MONTHLY REVENUE & MONTH-OVER-MONTH GROWTH", thin,
              f"{'Month':<10}{'Orders':>8}{'Revenue':>18}{'MoM growth':>16}"]
    for row in summary["monthly_revenue"]:
        growth = "n/a" if row["growth_pct"] is None else f"{row['growth_pct']:+.1f}%"
        lines.append(f"{row['month']:<10}{row['orders']:>8,}{money(row['revenue']):>18}{growth:>16}")
    lines.append("")

    lines += [f"LATEST {RECENT_TRANSACTIONS} TRANSACTIONS", thin]
    for row in summary["recent_transactions"]:
        lines.append(f"{row['date'][:16]}  {row['product'][:20]:<20}  "
                     f"{row['salesperson'][:10]:<10}{money(row['revenue']):>12}")
    lines.append("")

    if ingest.errors:
        lines += ["DATA QUALITY NOTES", thin]
        for location, message in ingest.errors[:10]:
            lines.append(f"  {location}: {message}")
        if len(ingest.errors) > 10:
            lines.append(f"  ... and {len(ingest.errors) - 10} more (see JSON summary)")
        lines.append("")

    lines.append(rule)
    return "\n".join(lines)


def write_outputs(report_text: str, summary: dict, ingest: IngestResult, report_path: str) -> str:
    """Write the text report to *report_path* and a JSON summary beside it.

    Returns the JSON path.
    """
    directory = os.path.dirname(os.path.abspath(report_path))
    os.makedirs(directory, exist_ok=True)

    json_path = os.path.splitext(report_path)[0] + ".json"
    if os.path.abspath(json_path) == os.path.abspath(report_path):
        raise ValueError("output path must not end in .json (it is used for the text report)")

    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(report_text + "\n")

    payload = dict(summary)
    payload["data_quality"] = {
        "files_read": dict(ingest.files_read),
        "skipped_records": [{"location": loc, "reason": msg} for loc, msg in ingest.errors],
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return json_path


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Consolidate CSV, JSON and log sales files into a report and JSON summary.")
    parser.add_argument("input_dir", nargs="?", default="sample_data",
                    help="directory containing sales files (default: sample_data)")
    parser.add_argument("-o", "--output", default="sales_report.txt",
                        help="text report path; JSON summary is written next to it "
                             "(default: sales_report.txt)")
    parser.add_argument("--top", type=int, default=5, metavar="N",
                        help="number of top products to list (default: 5)")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="do not print the report to the terminal")
    args = parser.parse_args(argv)
    if args.top < 1:
        parser.error("--top must be at least 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    if not os.path.isdir(args.input_dir):
        print(f"error: input directory not found: {args.input_dir}", file=sys.stderr)
        return 1

    ingest = ingest_directory(args.input_dir)
    if not ingest.records:
        print("error: no valid sales records found.", file=sys.stderr)
        for location, message in ingest.errors[:5]:
            print(f"  {location}: {message}", file=sys.stderr)
        return 1

    summary = analyze(ingest.records, top_n=args.top)
    report = format_report(summary, ingest, args.input_dir)

    try:
        json_path = write_outputs(report, summary, ingest, args.output)
    except (OSError, ValueError) as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(report)
    print(f"\nReport written to {args.output}\nSummary written to {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

