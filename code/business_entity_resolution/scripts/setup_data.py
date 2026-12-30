"""
Sets up the dataset in data/train and data/test and checks it.

Download student_resource.zip from
the Amazon ML Challenge 2026 portal (participants only)
put it in the repo folder and run:
    python scripts/setup_data.py

Other ways:
    python scripts/setup_data.py --zip path/to/student_resource.zip
    python scripts/setup_data.py --from-dir path/to/unzipped/student_resource
    python scripts/setup_data.py --count-rows     (also checks row counts)

If the data is already set up it just checks the files.
"""

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # scripts -> business_entity_resolution -> code -> root
sys.path.insert(0, str(ROOT / "code" / "business_entity_resolution" / "src"))

from er.config import DATA_DIR, EXPECTED_FILES  # noqa: E402

DEFAULT_ZIP = ROOT / "student_resource.zip"

# file name -> where it goes, e.g. "train_source1.tsv" -> "train/train_source1.tsv"
WHERE = {Path(rel).name: rel for rel in EXPECTED_FILES}


def is_mac_junk(path):
    # the zip was made on a mac so it has __MACOSX folders and ._ files, skip those
    return "__MACOSX" in path or Path(path).name.startswith("._")


def extract_zip(zip_path, data_dir):
    print(f"Extracting {zip_path} (takes a minute)")
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if info.is_dir() or is_mac_junk(info.filename) or name not in WHERE:
                continue
            dest = data_dir / WHERE[name]
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"  {name} ({info.file_size / 1e6:.0f} MB)")
            with z.open(info) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)


def copy_from_folder(src_dir, data_dir, link):
    for path in src_dir.rglob("*.tsv"):
        if is_mac_junk(str(path)) or path.name not in WHERE:
            continue
        dest = data_dir / WHERE[path.name]
        if dest.resolve() == path.resolve():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        print(f"  {path.name}")
        if link:
            os.link(path, dest)  # hard link, doesn't use extra space (same drive only)
        else:
            shutil.copyfile(path, dest)


def count_rows(path):
    n = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(64 * 1024 * 1024), b""):
            n += block.count(b"\n")
    return n - 1  # minus header


def check(data_dir, rows):
    print(f"\nChecking files in {data_dir}")
    all_ok = True
    for rel, (header, n_rows, n_bytes) in EXPECTED_FILES.items():
        path = data_dir / rel
        if not path.is_file():
            print(f"  missing      {rel}")
            all_ok = False
            continue
        with open(path, encoding="utf-8") as f:
            first_line = f.readline().rstrip("\r\n")
        if first_line != header:
            print(f"  wrong header {rel}: {first_line!r}")
            all_ok = False
            continue
        warn = []
        if path.stat().st_size != n_bytes:
            warn.append(f"size is {path.stat().st_size:,}, expected {n_bytes:,}")
        if rows and count_rows(path) != n_rows:
            warn.append(f"row count is not {n_rows:,}")
        print(f"  ok           {rel}" + (f"  (warning: {', '.join(warn)})" if warn else ""))

    if all_ok:
        print("\nAll good, data is ready.")
    else:
        print(f"\nSome files are missing. Put student_resource.zip in {ROOT} and run this again.")
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Set up the dataset in data/")
    parser.add_argument("--zip", type=Path, help="path to student_resource.zip")
    parser.add_argument("--from-dir", type=Path, help="path to the unzipped student_resource folder")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="where to put the data (default: data/)")
    parser.add_argument("--link", action="store_true", help="with --from-dir, hard link instead of copying")
    parser.add_argument("--count-rows", action="store_true", help="also check row counts")
    args = parser.parse_args()

    if args.zip and args.from_dir:
        parser.error("use either --zip or --from-dir, not both")

    already_there = all((args.data_dir / rel).is_file() for rel in EXPECTED_FILES)

    if args.zip:
        extract_zip(args.zip, args.data_dir)
    elif args.from_dir:
        print(f"Copying from {args.from_dir}")
        copy_from_folder(args.from_dir, args.data_dir, args.link)
    elif DEFAULT_ZIP.is_file() and not already_there:
        extract_zip(DEFAULT_ZIP, args.data_dir)
    elif not already_there:
        print(f"Couldn't find the data or {DEFAULT_ZIP.name}.")
        print("Download it from the Amazon ML Challenge 2026 portal (participants only)")
        print("and put it in the repo folder.")

    return 0 if check(args.data_dir, args.count_rows) else 1


if __name__ == "__main__":
    sys.exit(main())
