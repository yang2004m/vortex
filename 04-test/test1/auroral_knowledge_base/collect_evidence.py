"""Build an auditable discovery corpus; never promotes raw text to model-ready cards."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parent
QUERIES = {
    "旋绕与主弧": "auroral spiral vortex optical observations auroral arc all sky",
    "卷曲与折叠": "auroral curls folds optical arc distortion auroral forms observations",
    "波形反例": "auroral omega bands wave like auroral arc undulations all sky",
    "亮弧连续性": "all sky auroral arc skeleton ridge optical morphology image",
    "视场与投影": "auroral all sky imager fisheye projection lens distortion calibration",
    "云月与背景": "all sky auroral image classification clouds moon clear THEMIS optical",
}
SEEDS = {
    "10.1029/2000ja900172": "旋绕与主弧",
    "10.1029/2025gl114714": "旋绕与主弧",
    "10.1029/2024ja032413": "旋绕与主弧",
    "10.1029/2023ja031400": "旋绕与主弧",
    "10.5194/angeo-27-4317-2009": "旋绕与主弧",
    "10.1029/2005gl022650": "卷曲与折叠",
    "10.1029/2023gl107889": "卷曲与折叠",
    "10.1029/2010ja016334": "卷曲与折叠",
    "10.1029/98ja00619": "卷曲与折叠",
    "10.3390/universe9020079": "卷曲与折叠",
    "10.5194/angeo-35-1069-2017": "波形反例",
    "10.1029/2011ja017291": "波形反例",
    "10.1029/2021ja029908": "波形反例",
    "10.1029/2023ja031778": "亮弧连续性",
    "10.1016/j.jastp.2009.02.010": "视场与投影",
    "10.1109/tcyb.2019.2959261": "视场与投影",
    "10.5194/gi-3-241-2014": "视场与投影",
    "10.5194/gi-7-113-2018": "云月与背景",
    "10.1029/2018ja025274": "云月与背景",
    "10.1029/2024jh000292": "云月与背景",
}
VERIFIED_PDFS = {
    "10.1029/2023ja031400": ("https://arxiv.org/pdf/2205.00244v5", "https://arxiv.org/abs/2205.00244v5",
                            "submittedVersion"),
    "10.1029/2024jh000292": (
        "https://ntrs.nasa.gov/api/citations/20250000397/downloads/Automatic%20Detection.pdf?attachment=true",
        "https://ntrs.nasa.gov/citations/20250000397", "publishedVersion"),
    "10.3390/universe9020079": (
        "https://mdpi-res.com/d_attachment/universe/universe-09-00079/article_deploy/universe-09-00079.pdf",
        "https://www.mdpi.com/2218-1997/9/2/79", "publishedVersion"),
    "10.5194/angeo-27-4317-2009": (
        "https://angeo.copernicus.org/articles/27/4317/2009/angeo-27-4317-2009.pdf",
        "https://angeo.copernicus.org/articles/27/4317/2009/", "publishedVersion"),
    "10.5194/angeo-35-1069-2017": (
        "https://angeo.copernicus.org/articles/35/1069/2017/angeo-35-1069-2017.pdf",
        "https://angeo.copernicus.org/articles/35/1069/2017/", "publishedVersion"),
    "10.5194/gi-3-241-2014": (
        "https://gi.copernicus.org/articles/3/241/2014/gi-3-241-2014.pdf",
        "https://gi.copernicus.org/articles/3/241/2014/", "publishedVersion"),
    "10.5194/gi-7-113-2018": (
        "https://gi.copernicus.org/articles/7/113/2018/gi-7-113-2018.pdf",
        "https://gi.copernicus.org/articles/7/113/2018/", "publishedVersion"),
}
SEARCH_PATTERN = {
    "旋绕与主弧": r"vort(?:ex|ices|ical)|spiral|wind(?:ing|s)?",
    "卷曲与折叠": r"curl|fold|distortion|kink",
    "波形反例": r"omega|undulation|wave[- ]like",
    "亮弧连续性": r"skeleton|ridge|arc width|arc orientation|arc detection",
    "视场与投影": r"fisheye|projection|calibration|lens|all[- ]sky (?:imager|camera)",
    "云月与背景": r"cloud|moon|contamination|weather|classification|no aurora",
}
OBSERVATION = re.compile(r"observ|optical|all[- ]sky|imager|image|camera|photomet|morpholog", re.I)
MODES = re.compile(r"\b(?:rotation speed|flow velocity|temporal evolution|time series|time sequence|"
                   r"lifetimes?|time resolution|cadence|drift|propagat\w*)\b", re.I)
KEYWORDS = re.compile(r"spiral|vortex|vortices|curl|fold|bright arc|skeleton|ridge|neighboring arc|"
                      r"adjacent arc|hook|omega band|fisheye|lens distortion|projection|moon|cloud", re.I)
GOOD_LICENSES = {"cc-by", "cc-by-sa", "cc0", "public-domain"}
ARTICLE_TYPES = {"journal-article", "proceedings-article", "posted-content", "report", "dissertation"}
BAD_TITLES = re.compile(r"jupiter|saturn|uranus|neptune|mars\b|exoplanet|galax|solar corona|oceanic", re.I)
MAX_BYTES = 24 * 1024 * 1024


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dump_lines(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def plain(value):
    return " ".join(BeautifulSoup(value or "", "html.parser").get_text(" ", strip=True).split())


def as_doi(value):
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value or "", flags=re.I).strip().lower()


def license_name(value):
    normalized = (value or "").lower().strip()
    path = urlparse(normalized).path
    match = re.match(r"/licenses/(by(?:-sa)?)/[\d.]+/?$", path)
    if match and urlparse(normalized).hostname in {"creativecommons.org", "www.creativecommons.org"}:
        return "cc-" + match[1]
    if normalized.startswith(("https://creativecommons.org/publicdomain/zero/", "http://creativecommons.org/publicdomain/zero/")):
        return "cc0"
    return normalized if normalized in GOOD_LICENSES else None


class Client:
    def __init__(self, folder):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "AuroraEvidenceCollector/1.0 (local academic research)"})
        self.last_request = 0.0
        self.requests = []
        self.folder = folder

    def fetch(self, url, label, *, params=None, limit=MAX_BYTES):
        key = (label, url, {k: v for k, v in (params or {}).items() if k != "api_key"})
        if urlparse(url).scheme != "https":
            self.log(key, "non_https_skipped")
            return None
        time.sleep(max(0, 1.15 - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        try:
            with self.session.get(url, params=params, timeout=(9, 15), stream=True) as reply:
                if reply.status_code >= 400:
                    self.log(key, f"http_{reply.status_code}", final=reply.url.split("?")[0])
                    return None
                data = bytearray()
                for chunk in reply.iter_content(65536):
                    data.extend(chunk)
                    if len(data) > limit:
                        self.log(key, "size_limit", final=reply.url.split("?")[0])
                        return None
                if urlparse(reply.url).scheme != "https":
                    self.log(key, "non_https_redirect_skipped")
                    return None
                self.log(key, "ok", final=reply.url.split("?")[0], size=len(data))
                return bytes(data), reply.url, reply.headers.get("Content-Type", "")
        except requests.RequestException as exc:
            self.log(key, type(exc).__name__)
            return None

    def log(self, key, status, **details):
        label, url, params = key
        self.requests.append({"label": label, "url": url, "params": params, "status": status, **details})
        dump_lines(self.folder / "requests.jsonl", self.requests)

    def api(self, url, label, params=None):
        payload = self.fetch(url, label, params=params, limit=7 * 1024 * 1024)
        if payload:
            try:
                return json.loads(payload[0])
            except (ValueError, UnicodeError):
                self.log((label, url, {}), "invalid_json")
        return {}


def collect_candidates(client, rows):
    works = {}
    for topic, query in QUERIES.items():
        crossref = client.api("https://api.crossref.org/works", f"crossref_search:{topic}",
                              {"query.bibliographic": query, "rows": rows})
        for rank, work in enumerate(crossref.get("message", {}).get("items", []), 1):
            add_work(works, work, topic, f"crossref_search:{rank}")
    api_key = os.environ.get("OPENALEX_API_KEY")
    if api_key:
        for topic, query in QUERIES.items():
            reply = client.api("https://api.openalex.org/works", f"openalex_search:{topic}",
                               {"search": query, "per-page": rows, "api_key": api_key})
            for rank, work in enumerate(reply.get("results", []), 1):
                add_work(works, {"DOI": work.get("doi"), "title": [work.get("display_name") or ""],
                                 "published": {"date-parts": [[work.get("publication_year")]]}},
                         topic, f"openalex_search:{rank}")
    for doi, topic in SEEDS.items():
        existing = works.get(doi)
        if existing is None or not existing["work"].get("type"):
            result = client.api("https://api.crossref.org/works/" + quote(doi, safe="/"),
                                "crossref_seed:" + doi).get("message", {})
        else:
            result = existing["work"]
        add_work(works, result or {"DOI": doi}, topic, "curated_seed")
    screened = [screen(doi, item) for doi, item in works.items()]
    return sorted(screened, key=lambda record: (
        not record["seed"], record["decision"] == "excluded", -record["score"], record["doi"]))


def add_work(works, work, topic, source):
    doi = as_doi(work.get("DOI"))
    if not doi.startswith("10."):
        return
    record = works.setdefault(doi, {"work": work, "topics": set(), "sources": set()})
    if work.get("type") and not record["work"].get("type"):
        record["work"] = work
    record["topics"].add(topic)
    record["sources"].add(source)


def screen(doi, item):
    work = item["work"]
    title = plain(next(iter(work.get("title") or []), ""))
    abstract = plain(work.get("abstract"))
    text = f"{title} {abstract}"
    seed = "curated_seed" in item["sources"]
    topics = [key for key in QUERIES if key in item["topics"] and re.search(SEARCH_PATTERN[key], text, re.I)]
    if seed:
        topics = list(dict.fromkeys([SEEDS[doi], *topics]))
        decision, why = "seed", "预先核定的领域种子；全文许可另查"
    elif BAD_TITLES.search(title):
        decision, why = "excluded", "标题显示为行星、天文或海洋等异域任务"
    elif work.get("type") not in ARTICLE_TYPES:
        decision, why = "excluded", "未核实为研究文章或学术报告"
    elif not (re.search(r"auror", title, re.I) or re.search(r"auror", abstract, re.I)):
        decision, why = "excluded", "题名和可用摘要未出现极光主题"
    elif not topics or not OBSERVATION.search(text):
        decision, why = "excluded", "未同时命中候选主题及光学观测线索"
    else:
        decision, why = "screened_in", "文本初筛通过；不表示已精读或同意入卡"
    dates = (work.get("published") or {}).get("date-parts") or [[None]]
    return {
        "doi": doi, "title": title, "year": dates[0][0], "type": work.get("type"),
        "journal": next(iter(work.get("container-title") or []), ""),
        "authors": [person.get("family", "") for person in work.get("author", [])[:8]],
        "publisher_url": "https://doi.org/" + doi, "topics": topics,
        "raw_query_topics": sorted(item["topics"]), "sources": sorted(item["sources"]),
        "cross_validated": False, "seed": seed, "decision": decision, "reason": why,
        "score": len(topics) + int(bool(re.search(r"auror", title, re.I))) + int(bool(OBSERVATION.search(title))),
    }


def options(work):
    locations = [work.get("best_oa_location") or {}, *(work.get("locations") or [])]
    good = {}
    for loc in locations:
        license_id = license_name(loc.get("license"))
        if loc.get("is_oa") and license_id:
            for url in (loc.get("landing_page_url"), loc.get("pdf_url")):
                if url:
                    good.setdefault(url, {"url": url, "license": license_id,
                                          "license_raw": loc.get("license"), "version": loc.get("version"),
                                          "provider": (loc.get("source") or {}).get("display_name")})
    return list(good.values())


def extract_html(data):
    soup = BeautifulSoup(data, "html.parser")
    root = soup.select_one("article .article-body") or soup.select_one("div.article-body") or soup.find("article") or soup.find("main")
    if root is None:
        return []
    for node in root.select("nav, script, style, footer, .references, #references, .bibliography"):
        node.decompose()
    section = ""
    blocks = []
    for node in root.find_all(["h1", "h2", "h3", "h4", "p", "figcaption"]):
        content = " ".join(node.stripped_strings)
        if node.name in {"h1", "h2", "h3", "h4"}:
            section = content
            if re.match(r"^(?:\d+[.\s]+)?references\b", section, re.I):
                break
            continue
        if node.name == "p" and node.find_parent("figcaption"):
            continue
        blocks.append((content, section, "caption" if node.name == "figcaption" else "paragraph"))
    return blocks


def extract_pdf(data):
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    blocks = []
    for page_index, page in enumerate(reader.pages[:35], 1):
        text = page.extract_text() or ""
        text = re.split(r"(?im)^\s*references\s*$", text, maxsplit=1)
        for block in re.split(r"\n\s*\n|(?=\n\s*(?:Fig(?:ure)?\.?\s+\d+|Plate\s+\d+)[.: ])", text[0]):
            clean = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "-", block)
            kind = "caption_candidate" if re.match(r"\s*(?:Fig(?:ure)?\.?|Plate)\s+\d+", clean, re.I) else "page_excerpt"
            blocks.append((" ".join(clean.split()), "PDF page " + str(page_index), kind))
        if len(text) > 1:
            break
    return blocks


def snippets(blocks, record, provenance):
    seen = set()
    found = []
    for body, locator, kind in blocks:
        if len(body) < 70 or not KEYWORDS.search(body) or re.search(r"acknowledg|author contribution", locator, re.I):
            continue
        words = body.split()
        for offset in range(0, len(words), 140):
            chunk = " ".join(words[offset:offset + 140])
            if len(chunk) < 70 or not KEYWORDS.search(chunk):
                continue
            checksum = hashlib.sha256(chunk.encode()).hexdigest()
            if checksum in seen:
                continue
            seen.add(checksum)
            found.append({
                "chunk_id": f"{record['doi']}#{len(found) + 1:03d}", "doi": record["doi"],
                "source_url": provenance["accessed_url"], "license": provenance["license"],
                "source_sha256": provenance["sha256"], "locator": locator or "article body",
                "kind": kind, "topics": record["topics"],
                "scope_hint": "sequence_or_mixed" if MODES.search(chunk) else "unclassified",
                "review_status": "unreviewed", "text": chunk, "sha256": checksum,
            })
            if len(found) >= 28:
                return found
    return found


def check_source(client, record, allow_download):
    doi = record["doi"]
    key = os.environ.get("OPENALEX_API_KEY")
    info = client.api("https://api.openalex.org/works/https://doi.org/" + quote(doi, safe="/"),
                      "openalex_doi:" + doi, {"api_key": key} if key else None)
    status = {"doi": doi, "title": record["title"], "status": "metadata_unavailable", "tried": []}
    doi_match = as_doi(info.get("doi")) == doi
    if doi_match:
        if not record["title"]:
            record["title"] = plain(info.get("title"))
            record["year"] = info.get("publication_year")
            status["title"] = record["title"]
        else:
            record["cross_validated"] = any(s.startswith("crossref_search:") or s == "curated_seed" for s in record["sources"])
        record["sources"].append("openalex_doi")
        status["openalex_id"] = info.get("id")
        status["openalex_title"] = info.get("title")
        status["open_access"] = (info.get("open_access") or {}).get("is_oa")
    locations = options(info)
    if doi in VERIFIED_PDFS:
        url, evidence_url, version = VERIFIED_PDFS[doi]
        locations.insert(0, {"url": url, "license": "cc-by", "license_raw": "CC BY",
                             "version": version, "license_evidence_url": evidence_url,
                             "provider": "verified publisher or repository"})
    status["eligible_locations"] = locations
    if not locations:
        if doi_match:
            status["status"] = "no_verifiable_reusable_location"
        return status, []
    if not allow_download:
        status["status"] = "license_verified_not_fetched"
        return status, []
    for location in locations[:4]:
        result = client.fetch(location["url"], "fulltext:" + doi)
        if not result:
            status["tried"].append({"url": location["url"], "outcome": "fetch_failed"})
            continue
        data, final, content_type = result
        source = {**location, "accessed_url": final, "sha256": hashlib.sha256(data).hexdigest(),
                  "mime": content_type, "bytes": len(data)}
        try:
            if data.lstrip().startswith(b"%PDF-"):
                blocks = extract_pdf(data)
            elif "html" in content_type.lower():
                blocks = extract_html(data)
            else:
                blocks = []
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            status["tried"].append({"url": final, "outcome": type(exc).__name__})
            continue
        chunks = snippets(blocks, record, source)
        if chunks and (doi in VERIFIED_PDFS or len(chunks) >= 4):
            status.update({"status": "extracted_unreviewed", "source": source, "chunks": len(chunks)})
            return status, chunks
        status["tried"].append({"url": final, "outcome": "no_relevant_text_extracted"})
    status["status"] = "eligible_but_unavailable_or_unparsed"
    return status, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=30)
    parser.add_argument("--check-limit", type=int, default=30)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rows <= 60 or not 0 <= args.check_limit <= 80:
        parser.error("rows must be 1–60; check-limit must be 0–80")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    client = Client(out)
    dump_json(out / "config.json", {
        "utc_started": datetime.now(timezone.utc).isoformat(), "queries": QUERIES, "rows_per_query": args.rows,
        "check_limit": args.check_limit, "metadata_only": args.metadata_only, "seed_dois": SEEDS,
        "accepted_licenses": sorted(GOOD_LICENSES), "openalex_keyword_api_enabled": bool(os.getenv("OPENALEX_API_KEY")),
        "notes": "Raw extracts are not reviewed evidence cards. Failed requests are not retried automatically.",
    })
    candidates = collect_candidates(client, args.rows)
    dump_lines(out / "candidates.jsonl", candidates)
    print(f"Found {len(candidates)} unique DOI candidates; checking a bounded shortlist.", flush=True)
    shortlist = [item for item in candidates if item["decision"] != "excluded"][:args.check_limit]
    checked, raw = [], []
    for record in shortlist:
        status, chunks = check_source(client, record, not args.metadata_only)
        checked.append(status)
        raw.extend(chunks)
        dump_lines(out / "sources.jsonl", checked)
        dump_lines(out / "raw_chunks.jsonl", raw)
        print(f"{record['doi']} {status['status']} ({len(chunks)})", flush=True)
    dump_lines(out / "sources.jsonl", checked)
    dump_lines(out / "raw_chunks.jsonl", raw)
    dump_lines(out / "candidates.jsonl", candidates)
    statuses = {row["doi"]: row["status"] for row in checked}
    with (out / "screening.tsv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ("doi", "title", "year", "journal", "topics", "decision", "reason", "access_status",
                  "sources", "cross_validated")
        writer = csv.DictWriter(handle, fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for record in candidates:
            writer.writerow({**record, "topics": "; ".join(record["topics"]), "sources": "; ".join(record["sources"]),
                             "access_status": statuses.get(record["doi"], "not_checked")})
    summary = {"candidates": len(candidates), "screening": dict(Counter(c["decision"] for c in candidates)),
               "cross_validated": sum(c["cross_validated"] for c in candidates),
               "availability": dict(Counter(s["status"] for s in checked)), "checked": len(checked),
               "raw_chunks": len(raw), "requests": dict(Counter(r["status"] for r in client.requests))}
    dump_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
