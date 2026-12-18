"""Lexical feature extraction for raw URL strings (no network access, no page content).

Every feature is computed from the URL text only, so the pipeline is fully offline and
reproducible. Features that are *dataset-collection artefacts* (e.g. presence of an
``http://`` scheme or a leading ``www.``) are computed here on purpose so that the leakage
audit in the notebook can measure and then justify dropping them.
"""
import math
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

# Keywords frequently found in phishing URLs (credential harvesting, fake payment/prize pages)
SUSPICIOUS = ["login", "signin", "secure", "account", "update", "verify", "confirm", "bank",
              "webscr", "password", "paypal", "ebay", "cmd", "submit", "billing", "support",
              "alert", "suspend", "limited", "wallet", "free", "bonus", "lucky", "click"]
# Brands that phishers commonly impersonate (used for "brand in path but not in domain" flags)
BRANDS = ["paypal", "ebay", "apple", "google", "microsoft", "amazon", "facebook", "skype",
          "americanexpress", "visa", "mastercard", "chase", "wellsfargo", "bankofamerica",
          "hsbc", "dropbox", "linkedin", "yahoo", "netflix", "alibaba"]
# Second-level labels used in country-code domains (e.g. "co" in example.co.uk) for the eTLD+1 heuristic
SLD = {"co", "com", "org", "net", "ac", "gov", "edu", "or", "ne", "go", "mil"}
# Regular expressions: dotted-quad IPv4 host, %XX percent-encoding, trailing file extension
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
PCT_RE = re.compile(r"%[0-9a-fA-F]{2}")
EXT_RE = re.compile(r"\.([a-zA-Z0-9]{2,5})$")


def entropy(s: str) -> float:
    # Shannon entropy H = -sum(p_c * log2 p_c) over characters c; high for random-looking strings
    if not s:
        return 0.0  # empty string carries no information
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def split_host(url: str):
    """Return (has_scheme, host, port_present, path, query). Never raises on malformed URLs."""
    has_scheme = "://" in url[:12]  # most corpus URLs have no scheme, so it is only an artefact candidate
    try:
        # urlsplit needs a leading "//" to recognise the host when the scheme is absent
        u = urlsplit(url if has_scheme else "//" + url)
        host = (u.hostname or "").lower()
        return has_scheme, host, (u.port is not None if _safe_port(u) else False), u.path, u.query
    except ValueError:  # e.g. malformed IPv6 brackets -> crude manual fallback
        rest = url.split("://", 1)[-1]               # drop the scheme if present
        hostport, _, tail = rest.partition("/")      # host[:port] is everything before the first "/"
        path, _, query = ("/" + tail).partition("?")  # split the remainder into path and query
        return has_scheme, hostport.split(":")[0].strip("[]").lower(), ":" in hostport, path, query


def _safe_port(u):
    """True if the port part of a parsed URL is valid (accessing .port raises ValueError otherwise)."""
    try:
        u.port  # property access validates the port number
        return True
    except ValueError:
        return False


def registered_domain(host: str) -> str:
    """Cheap eTLD+1 approximation (no external PSL needed)."""
    if not host:
        return ""  # malformed URL: no host
    if IP_RE.match(host):
        return host  # an IP address is its own "domain"
    p = host.split(".")
    if len(p) <= 2:
        return host  # already of the form name.tld
    if len(p[-1]) == 2 and p[-2] in SLD:
        return ".".join(p[-3:])  # country-code SLD such as example.co.uk -> keep three labels
    return ".".join(p[-2:])  # default: last two labels (eTLD+1)


def tld_of(host: str) -> str:
    """Top-level domain = text after the last dot ("" for hosts without a dot)."""
    return host.rsplit(".", 1)[-1] if "." in host else ""


def extract_one(url: str) -> dict:
    """Compute all lexical features of ONE URL string (pure string processing, no network access)."""
    url = url.strip()
    low = url.lower()  # lower-case copy for keyword matching
    has_scheme, host, has_port, path, query = split_host(url)
    L = max(len(url), 1)    # URL length, clamped to 1 to avoid division by zero in ratios
    HL = max(len(host), 1)  # host length, clamped for the same reason
    labels = [x for x in host.split(".") if x]  # dot-separated host labels
    rd = registered_domain(host)
    # number of sub-domain labels = labels minus the registered-domain labels (2, or 3 for co.uk-style hosts)
    n_sub = max(len(labels) - (3 if (len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in SLD) else 2), 0)
    segs = [s for s in path.split("/") if s]     # non-empty path segments
    m = EXT_RE.search(path)                      # file extension of the last path component
    ext = m.group(1).lower() if m else ""
    digits = sum(ch.isdigit() for ch in url)     # counters reused by several ratio features below
    letters = sum(ch.isalpha() for ch in url)
    hdigits = sum(ch.isdigit() for ch in host)
    vowels = sum(ch in "aeiou" for ch in host)
    d = {  # feature dictionary: one entry per model input (plus 4 audited artefact candidates)
        # --- lengths / counts
        "url_len": len(url), "host_len": len(host), "path_len": len(path), "query_len": len(query),
        "n_dots_url": url.count("."), "n_hyphen_url": url.count("-"), "n_underscore_url": url.count("_"),
        "n_slash_url": url.count("/"), "n_qmark_url": url.count("?"), "n_eq_url": url.count("="),
        "n_at_url": url.count("@"), "n_amp_url": url.count("&"), "n_pct_enc": len(PCT_RE.findall(url)),
        "n_digits_url": digits, "n_upper_url": sum(ch.isupper() for ch in url),
        "digit_ratio_url": digits / L, "letter_ratio_url": letters / L,
        "n_double_slash_path": path.count("//"),
        # --- host
        "n_dots_host": host.count("."), "n_hyphen_host": host.count("-"), "n_digits_host": hdigits,
        "digit_ratio_host": hdigits / HL, "vowel_ratio_host": vowels / HL,
        "n_subdomains": n_sub, "host_is_ip": int(bool(IP_RE.match(host))), "has_port": int(has_port),
        "max_label_len": max((len(x) for x in labels), default=0), "tld_len": len(tld_of(host)),
        "rd_len": len(rd), "host_entropy": entropy(host), "url_entropy": entropy(url),
        # --- path / query
        "n_path_segs": len(segs), "max_seg_len": max((len(s) for s in segs), default=0),
        "n_params": len([q for q in query.split("&") if q]), "has_ext": int(bool(ext)),
        "ext_php": int(ext == "php"), "ext_html": int(ext in ("html", "htm")),
        "ext_asp": int(ext in ("asp", "aspx", "jsp", "cgi")), "path_entropy": entropy(path),
        # --- semantics
        "n_susp_kw_url": sum(k in low for k in SUSPICIOUS),
        "n_susp_kw_host": sum(k in host for k in SUSPICIOUS),
        "brand_in_path_not_domain": int(any((b in (path + query).lower()) and (b not in rd) for b in BRANDS)),
        "brand_in_subdomain": int(any(b in host.replace(rd, "") for b in BRANDS)),
        # --- dataset-artefact candidates (audited, expected to be DROPPED)
        "art_has_scheme": int(has_scheme), "art_starts_www": int(host.startswith("www.")),
        "art_ends_slash": int(url.endswith("/")), "art_has_path": int(len(path) > 1),
    }
    return d


def build_feature_frame(urls: pd.Series) -> pd.DataFrame:
    """Apply extract_one to every URL and return a feature table with the same index as the input."""
    rows = [extract_one(u) for u in urls.astype(str).values]
    return pd.DataFrame(rows, index=urls.index)


def group_keys(urls: pd.Series) -> pd.DataFrame:
    """Identifier columns (host, registered domain, TLD). Used ONLY as group/shift keys, never as model inputs."""
    hosts = [split_host(u.strip())[1] for u in urls.astype(str).values]
    return pd.DataFrame({"host": hosts,
                         "reg_domain": [registered_domain(h) for h in hosts],
                         "tld": [tld_of(h) for h in hosts]}, index=urls.index)
