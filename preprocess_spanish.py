import argparse
import glob
import random
import re
from pathlib import Path


TAG_RE = re.compile(r"<[^>]+>")


def clean_line(text: str) -> str:
    text = TAG_RE.sub(" ", text)
    text = text.replace("&quot;", '"').replace("&amp;", "&")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def iter_articles_from_file(path: Path):
    buffer = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line == "ENDOFARTICLE.":
                if buffer:
                    yield " ".join(buffer)
                buffer = []
                continue

            cleaned = clean_line(line)
            if len(cleaned) < 10:
                continue
            buffer.append(cleaned)

    if buffer:
        yield " ".join(buffer)


def preprocess_dataset(
    data_dir: Path,
    output_dir: Path,
    valid_fraction: float,
    min_chars: int,
    max_articles: int | None,
    seed: int,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.txt"
    valid_path = output_dir / "valid.txt"

    files = sorted(Path(p) for p in glob.glob(str(data_dir / "spanishText_*")))
    if not files:
        raise FileNotFoundError(
            f"No input files matching 'spanishText_*' were found in {data_dir}"
        )

    rng = random.Random(seed)
    written = 0

    with train_path.open("w", encoding="utf-8") as train_handle, valid_path.open(
        "w", encoding="utf-8"
    ) as valid_handle:
        for file_path in files:
            for article in iter_articles_from_file(file_path):
                article = article.strip()
                if len(article) < min_chars:
                    continue

                if rng.random() < valid_fraction:
                    valid_handle.write(article + "\n")
                else:
                    train_handle.write(article + "\n")

                written += 1
                if max_articles is not None and written >= max_articles:
                    break

            if max_articles is not None and written >= max_articles:
                break

    return files, train_path, valid_path, written


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess the Kaggle Spanish corpus into train/valid text files."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing the unzipped spanishText_* files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("processed"),
        help="Directory to write train.txt and valid.txt.",
    )
    parser.add_argument(
        "--valid-fraction",
        type=float,
        default=0.02,
        help="Fraction of articles to place in the validation split.",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=120,
        help="Minimum article length to keep after cleaning.",
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=2_000_000,
        help="Maximum number of articles to write. Use a negative value for no cap.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for the train/validation split.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    max_articles = None if args.max_articles < 0 else args.max_articles

    files, train_path, valid_path, written = preprocess_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        valid_fraction=args.valid_fraction,
        min_chars=args.min_chars,
        max_articles=max_articles,
        seed=args.seed,
    )

    print(f"Found {len(files)} input files")
    print(f"Wrote articles: {written}")
    print(f"Train file: {train_path}")
    print(f"Valid file: {valid_path}")


if __name__ == "__main__":
    main()
