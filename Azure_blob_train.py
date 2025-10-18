import os
import pandas as pd
import requests
from azure.storage.blob import BlobServiceClient, BlobClient
import concurrent.futures
from tqdm import tqdm
from dotenv import load_dotenv

# ======================
# Load environment variables
# ======================
load_dotenv()

CONNECTION_STRING = os.getenv('AZURE_STORAGE_CONNECTION_STRING')
CONTAINER_NAME = os.getenv('CONTAINER_NAME', 'train_images')
START_ROW = int(os.getenv('START_ROW', 25000))
END_ROW = int(os.getenv('END_ROW', 50000))
MAX_WORKERS = int(os.getenv('MAX_WORKERS', 20))
TIMEOUT_SECONDS = int(os.getenv('TIMEOUT_SECONDS', 15))
LOG_FILE_PATH = os.getenv('LOG_FILE_PATH', 'logs/failed_train_uploads.txt')
INPUT_CSV_PATH = os.getenv('INPUT_CSV_PATH')
OUTPUT_CSV_PATH = os.getenv('OUTPUT_CSV_PATH')
ID_COLUMN = os.getenv('ID_COLUMN', 'sample_id')
URL_COLUMN = os.getenv('URL_COLUMN', 'image_link')

# ======================
# STEP 0: Create Container if it doesn't exist
# ======================
service_client = BlobServiceClient.from_connection_string(CONNECTION_STRING)
container_client = service_client.get_container_client(CONTAINER_NAME)

if not container_client.exists():
    container_client.create_container()
    print(f"Container '{CONTAINER_NAME}' created.")
else:
    print(f"Container '{CONTAINER_NAME}' already exists.")

# ======================
# STEP 1: Create CSV subset (rows 25k to 50k)
# ======================
print(f"Reading rows {START_ROW} to {END_ROW} from '{os.path.basename(INPUT_CSV_PATH)}'...")

try:
    # skip first START_ROW rows, then read END_ROW-START_ROW rows
    df = pd.read_csv(INPUT_CSV_PATH, skiprows=range(1, START_ROW+1), nrows=END_ROW-START_ROW)
    df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"Success! Created CSV subset: {OUTPUT_CSV_PATH} ({len(df)} rows)")
except FileNotFoundError:
    print(f"ERROR: File not found at '{INPUT_CSV_PATH}'.")
    exit()
except Exception as e:
    print(f"ERROR: {e}")
    exit()

# ======================
# STEP 2: Define Upload Function
# ======================
def download_and_upload_image(args):
    product_id, image_url = args
    blob_name = f"{product_id}.jpg"  # each image named as <sample_id>.jpg

    try:
        blob_client = BlobClient.from_connection_string(
            conn_str=CONNECTION_STRING,
            container_name=CONTAINER_NAME,
            blob_name=blob_name
        )

        # Skip if already uploaded
        if blob_client.exists():
            return 'skipped', image_url

        # Validate URL
        if not isinstance(image_url, str) or not image_url.startswith('http'):
            return 'invalid_url', image_url

        # Download & upload
        with requests.get(image_url, timeout=TIMEOUT_SECONDS, stream=True) as response:
            response.raise_for_status()
            blob_client.upload_blob(response.raw, overwrite=True)

        return 'success', image_url

    except requests.exceptions.RequestException:
        return 'failed_download', image_url
    except Exception:
        return 'failed_azure_upload', image_url

# ======================
# STEP 3: Main Upload Process
# ======================
def main():
    if not CONNECTION_STRING:
        print("ERROR: Missing 'AZURE_STORAGE_CONNECTION_STRING' in .env")
        return

    try:
        df_subset = pd.read_csv(OUTPUT_CSV_PATH)
    except FileNotFoundError:
        print(f"ERROR: File '{OUTPUT_CSV_PATH}' not found.")
        return

    tasks = [(row[ID_COLUMN], row[URL_COLUMN]) for _, row in df_subset.iterrows()]
    failed_uploads = []

    print(f"Uploading {len(tasks)} images to container '{CONTAINER_NAME}'...")

    # Multi-threaded upload
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(tqdm(executor.map(download_and_upload_image, tasks), total=len(tasks)))

    # Log failed uploads
    for status, url in results:
        if status not in ['success', 'skipped']:
            failed_uploads.append((status, url))

    if failed_uploads:
        print(f"\nCompleted with {len(failed_uploads)} failures.")
        os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
        with open(LOG_FILE_PATH, 'w') as f:
            for status, url in failed_uploads:
                f.write(f"{status}: {url}\n")
        print(f"Failed URLs saved to '{LOG_FILE_PATH}'.")
    else:
        print("\nAll images uploaded successfully or skipped if already present!")

if __name__ == "__main__":
    main()
