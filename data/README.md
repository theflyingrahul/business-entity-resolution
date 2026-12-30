# data

The dataset is NOT in git (it's around 2.5 GB, GitHub won't take it). Everyone keeps their own copy here.

## Setup

1. Download `student_resource.zip` from Google Drive: the Amazon ML Challenge 2026 portal (participants only)
2. Put the zip in the main repo folder (same place as the main README.md, not inside this data folder)
3. From the repo folder run:

```bash
python code/business_entity_resolution/scripts/setup_data.py
```

That's it. It extracts the tsv files from the zip into the right folders and checks them.
The zip and everything in here is in .gitignore so you won't push it by mistake.

If your zip is somewhere else you can also give the path:

```bash
python code/business_entity_resolution/scripts/setup_data.py --zip path/to/student_resource.zip
```

or if you already unzipped it:

```bash
python code/business_entity_resolution/scripts/setup_data.py --from-dir path/to/student_resource
```

## What it should look like after

```
data/
    train/
        train_source1.tsv        2,206,821 rows
        train_source2.tsv        5,034,616 rows
        train_source3.tsv        5,285,603 rows
        train_ground_truth.tsv   2,206,821 rows
    test/
        test_source1.tsv         1,732,544 rows
        test_source2.tsv         4,887,273 rows
        test_source3.tsv         5,082,316 rows
    cache/                       put your parquet files / features / anything you generate here
```

Run `python code/business_entity_resolution/scripts/setup_data.py` again anytime to check your files are fine (add `--count-rows`
to also check the row counts).

## Using it in code

Don't hardcode paths like `C:/Users/.../train_source1.tsv`, it'll break for everyone else.
Use the paths from `er/config.py`:

```python
from er.config import check_data, source_paths, ground_truth_path, CACHE_DIR
from er.io import read_source, read_ground_truth

check_data(("train",))  # gives a proper error if the data isn't set up
paths = source_paths("train")  # {'s1': ..., 's2': ..., 's3': ...}
s1 = read_source(paths["s1"], nrows=100000)  # use nrows while testing, full files are huge
gt = read_ground_truth(ground_truth_path())
```

If you want to keep the data on some other drive, set the `ER_DATA_DIR` environment variable to a folder
that has `train/` and `test/` inside it, and the code will read from there.

Don't edit the files in train/ and test/, save anything new in cache/.
