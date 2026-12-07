"""Download a small curated subset of scanned invoice samples from Hugging Face."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def fetch_samples(count: int, out_dir: Path) -> None:
    """Stream `count` invoices from Navneetkumar11/rvl-cdip-invoice-extracted and save JPEGs + metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(
        "Navneetkumar11/rvl-cdip-invoice-extracted",
        split="train",
        streaming=True,
    )

    samples: list[dict] = []
    for idx, row in enumerate(ds.take(count), start=1):
        img_name = f"rvl_invoice_{idx:02d}.jpg"
        img_path = out_dir / img_name
        row["image"].convert("RGB").save(img_path, format="JPEG", quality=92)

        extracted_raw = row.get("extracted")
        try:
            extracted_parsed = (
                json.loads(extracted_raw)
                if isinstance(extracted_raw, str)
                else extracted_raw
            )
        except json.JSONDecodeError:
            extracted_parsed = extracted_raw

        samples.append(
            {
                "file": img_name,
                "source_filename": row.get("filename"),
                "label_name": row.get("label_name"),
                "di_confidence": row.get("di_confidence"),
                "extraction_confidence": row.get("extraction_confidence"),
                "raw_ocr_text": row.get("raw_ocr_text"),
                "reference_extracted": extracted_parsed,
            }
        )
        print(f"Saved {img_path} ({row.get('filename')})")

    metadata_path = out_dir / "reference_metadata.json"
    metadata_path.write_text(json.dumps(samples, indent=2), encoding="utf-8")
    print(f"Saved {len(samples)} samples and metadata to {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch sample invoices from Hugging Face.")
    parser.add_argument("--count", type=int, default=10, help="Number of invoices to fetch.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/sample_invoices/rvl_cdip"),
        help="Destination directory for sample JPEGs and reference metadata.",
    )
    args = parser.parse_args()
    fetch_samples(count=args.count, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
