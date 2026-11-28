#!/usr/bin/env python3
"""Laedt die Schritt-PDFs als Datei-Bloecke in die jeweiligen Notion-Schritt-Toggles.

Titelbasiert: Die Toggle-IDs aendern sich bei jedem Rebuild der Fahrplan-Seite,
deshalb wird der Ziel-Toggle ueber seinen Titel gesucht (z. B. "Schritt 3").
Idempotent: Existiert bereits ein PDF-Block im Toggle, wird er ersetzt.
"""
import json, os, pathlib, subprocess, sys

TOKEN = os.environ["NOTION_API_KEY"]
VER = "2022-06-28"
BASE = "https://api.notion.com/v1"
# Ziel-Seite: "Projekt-Fahrplan: Fraud Detection". Page-ID per Umgebungsvariable.
PARENT = os.environ["NOTION_FAHRPLAN_PAGE_ID"]

STEPS = [
    ("Schritt 1", "pdf/01_datenqualitaet.pdf"),
    ("Schritt 2", "pdf/02_split_und_bereinigung.pdf"),
    ("Schritt 3", "pdf/03_metrikgeruest.pdf"),
    ("Schritt 4", "pdf/04_baseline.pdf"),
    ("Schritt 5", "pdf/05_imbalance.pdf"),
    ("Schritt 6", "pdf/06_lightgbm.pdf"),
    ("Schritt 7", "pdf/07_kostenmatrix.pdf"),
    ("Schritt 8", "pdf/08_signifikanz.pdf"),
    ("Schritt 9", "pdf/09_shap.pdf"),
    ("Schritt 10", "pdf/10_betrieb.pdf"),
]


def curl(args, data=None):
    r = subprocess.run(["curl", "-s", *args], input=data, capture_output=True, timeout=300)
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"raw": r.stdout.decode("utf-8", "replace")[:400]}


def hdr():
    return ["-H", f"Authorization: Bearer {TOKEN}", "-H", f"Notion-Version: {VER}"]


def list_children(block_id, page_size=100):
    d = curl(["-X", "GET", f"{BASE}/blocks/{block_id}/children?page_size={page_size}", *hdr(),
              "--max-time", "60"])
    return d.get("results", [])


def find_toggle(label):
    """Toggle-Block mit passendem Titel finden -> (id, kind_ids)."""
    import re
    for b in list_children(PARENT):
        if b["type"] != "toggle":
            continue
        title = "".join(x.get("plain_text", "") for x in b["toggle"]["rich_text"])
        # Titel beginnt ggf. mit Status-Emoji ("✅ Schritt 1 — ..."); Wortgrenze pruefen,
        # damit "Schritt 1" nicht auf "Schritt 10" matcht.
        if re.search(rf"\b{re.escape(label)}\b(?!\d)", title):
            kids = list_children(b["id"])
            return b["id"], kids
    return None, []


def upload_file(path):
    p = pathlib.Path(path)
    meta = curl(["-X", "POST", f"{BASE}/file_uploads", *hdr(),
                 "-H", "Content-Type: application/json", "--data-binary", "@-", "--max-time", "60"],
                json.dumps({"filename": p.name, "content_type": "application/pdf",
                            "content_length": p.stat().st_size}).encode())
    if "upload_url" not in meta:
        print("  FEHLER Anlegen:", str(meta)[:200]); return None
    up = curl(["-X", "POST", meta["upload_url"], *hdr(),
               "-F", f"file=@{p};type=application/pdf", "--max-time", "300"])
    if up.get("status") != "uploaded":
        print("  FEHLER Upload:", str(up)[:200]); return None
    print(f"  hochgeladen: {p.name} ({p.stat().st_size/1024:.0f} KB)")
    return meta["id"]


def append_file(toggle_id, uid, caption):
    blk = {"children": [{"object": "block", "type": "file",
            "file": {"type": "file_upload", "file_upload": {"id": uid},
                     "caption": [{"type": "text", "text": {"content": caption}}]}}]}
    r = curl(["-X", "PATCH", f"{BASE}/blocks/{toggle_id}/children", *hdr(),
              "-H", "Content-Type: application/json", "--data-binary", "@-", "--max-time", "90"],
             json.dumps(blk, ensure_ascii=False).encode())
    if r.get("object") == "error":
        print("  FEHLER Anhaengen:", r.get("code"), r.get("message")); return False
    return True


if __name__ == "__main__":
    for label, path in STEPS:
        if not pathlib.Path(path).exists():
            print(f"{label}: Datei fehlt -> {path}"); continue
        tid, kids = find_toggle(label)
        if not tid:
            print(f"{label}: Toggle nicht gefunden"); continue
        print(f"{label} ({tid[:8]}…)")
        # alte PDF-Bloecke entfernen (idempotent)
        for k in kids:
            if k["type"] == "file":
                curl(["-X", "DELETE", f"{BASE}/blocks/{k['id']}", *hdr(), "--max-time", "30"])
                print("  alten PDF-Block entfernt")
        uid = upload_file(path)
        if uid and append_file(tid, uid, f"{label} — Notebook als PDF (Code + Erklärungen)"):
            print("  ✅ angehaengt")
