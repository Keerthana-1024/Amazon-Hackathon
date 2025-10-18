import json
import os
import time
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
import requests
from tqdm import tqdm


class StructuredFeatureExtractor:
    """Extract structured features from product descriptions using Ollama's API."""

    def __init__(
        self,
        model_name: str = "mistral:7b-instruct",
        base_url: str = "http://localhost:11434",
        generate_endpoint: str = "/api/generate",
        max_retries: int = 3,
        retry_delay: float = 5.0,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.generate_endpoint = generate_endpoint
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.session = requests.Session()

        # Schema (for prompt clarity only)
        self.schema = {
            "brand": "string or null",
            "title": "string",
            "product_type": "string or null",
            "key_specs": [{"name": "string", "value": "string"}],
            "flags": ["string"],
            "price_signals": ["string"],
            "confidence": "high | medium | low",
        }

    def _make_request(self, prompt: str) -> Dict[str, Any]:
        """Call Ollama API with retries."""
        url = f"{self.base_url}{self.generate_endpoint}"
        system_prompt = f"""Extract structured information from the product description below.
Return a JSON object following this schema:
{json.dumps(self.schema, indent=2)}
"""

        for attempt in range(self.max_retries):
            try:
                response = self.session.post(
                    url,
                    json={
                        "model": self.model_name,
                        "system": system_prompt,
                        "prompt": prompt,
                        "format": "json",
                        "stream": False,
                    },
                    timeout=120,
                )
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, json.JSONDecodeError) as e:
                if attempt == self.max_retries - 1:
                    print(f"❌ Failed after {self.max_retries} retries: {e}")
                    return {}
                time.sleep(self.retry_delay * (attempt + 1))
        return {}

    def extract_features(self, text: str) -> Dict[str, Any]:
        """Extract structured fields from one text."""
        try:
            response = self._make_request(text)
            if not response:
                return {}

            response_text = response.get("response", "{}")
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start >= 0 and end > start:
                response_text = response_text[start:end]

            try:
                result = json.loads(response_text)
            except json.JSONDecodeError as je:
                print(f"⚠️ JSON parse error: {je}\nResponse: {response_text[:200]}...")
                return {}

            for field in ["pack_qty", "unit", "normalized_specs", "short_summary"]:
                result.pop(field, None)

            result.setdefault("key_specs", [])
            result.setdefault("flags", [])
            result.setdefault("price_signals", [])
            result.setdefault("confidence", "medium")

            return result

        except Exception as e:
            print(f"⚠️ Error processing text: {str(e)}")
            return {}

    def process_batch(
        self,
        texts: List[str],
        sample_ids: List[str],
        output_file: str,
        existing_ids: set,
        progress_file: str,
        show_progress: bool = True,
    ):
        """Process one chunk (saves after each item)."""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "a", encoding="utf-8") as f_out:
            for sid, text in tqdm(zip(sample_ids, texts), total=len(texts), disable=not show_progress):
                if sid in existing_ids:
                    continue

                try:
                    features = self.extract_features(text)
                    record = {"sample_id": sid, "features": features}
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f_out.flush()
                    existing_ids.add(sid)

                    with open(progress_file, "w") as f_prog:
                        json.dump({"processed_ids": list(existing_ids)}, f_prog)

                except Exception as e:
                    print(f"⚠️ Error processing item {sid}: {str(e)}")
                    continue


def process_dataset(
    input_file: str,
    text_column: str = "catalog_content",
    id_column: str = "sample_id",
    output_dir: str = "structured_output",
    model_name: str = "mistral:7b-instruct",
    chunk_size: int = 5,
    show_progress: bool = True,
):
    """Chunked, resumable processing of dataset."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_file)
    df = df.tail(10)
    texts = df[text_column].fillna("").astype(str).tolist()
    ids = df[id_column].astype(str).tolist()
    total_samples = len(texts)

    extractor = StructuredFeatureExtractor(model_name=model_name)

    progress_file = os.path.join(output_dir, "progress.json")
    if os.path.exists(progress_file):
        with open(progress_file, "r") as f:
            progress = json.load(f)
        processed_ids = set(progress.get("processed_ids", []))
        print(f"🔁 Resuming: {len(processed_ids)} items already extracted.")
    else:
        progress = {"processed_ids": []}
        processed_ids = set()

    # ✅ CHANGE — manually resume from item 1471
    manual_resume_index = 1471
    print(f"⚙️ Manually resuming from item #{manual_resume_index}")
    texts = texts[manual_resume_index - 1 :]
    ids = ids[manual_resume_index - 1 :]
    total_samples = len(texts)

    start_time = time.time()

    for chunk_start in range(0, total_samples, chunk_size):
        chunk_end = min(chunk_start + chunk_size, total_samples)
        chunk_id = f"chunk_{chunk_start + manual_resume_index - 1:06d}_to_{chunk_end + manual_resume_index - 1:06d}"
        chunk_file = os.path.join(output_dir, f"{chunk_id}.jsonl")

        print(f"\n🧩 Processing {chunk_id} ({chunk_end - chunk_start} items)")

        extractor.process_batch(
            texts=texts[chunk_start:chunk_end],
            sample_ids=ids[chunk_start:chunk_end],
            output_file=chunk_file,
            existing_ids=processed_ids,
            progress_file=progress_file,
            show_progress=show_progress,
        )

        progress["processed_ids"] = list(processed_ids)
        with open(progress_file, "w") as f:
            json.dump(progress, f, indent=2)

        print(f"✅ Saved chunk {chunk_id}")

    print(f"\n🏁 Completed remaining {total_samples} samples.")
    print(f"Total time: {(time.time() - start_time)/60:.2f} min")
    print(f"Output saved in: {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract structured features using Ollama locally")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output-dir", default="structured_output", help="Directory for outputs")
    parser.add_argument("--text-column", default="catalog_content", help="Text column name")
    parser.add_argument("--id-column", default="sample_id", help="Unique ID column")
    parser.add_argument("--model", default="mistral:7b-instruct", help="Ollama model to use")
    parser.add_argument("--chunk-size", type=int, default=5000, help="Chunk size for processing")
    parser.add_argument("--no-progress", action="store_false", dest="show_progress", help="Hide progress bar")

    args = parser.parse_args()

    process_dataset(
        input_file=args.input,
        text_column=args.text_column,
        id_column=args.id_column,
        output_dir=args.output_dir,
        model_name=args.model,
        chunk_size=args.chunk_size,
        show_progress=args.show_progress,
    )
