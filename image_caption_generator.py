import ollama
import base64
from PIL import Image
from io import BytesIO
from azure.storage.blob import BlobServiceClient
from tqdm import tqdm
import pandas as pd
import warnings
import os
import time
from typing import List
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv() 
# Suppress warnings from dependencies
warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------------
# Configuration & Azure Setup
# ------------------------------------

# SECURELY FETCH CONNECTION STRING FROM ENVIRONMENT VARIABLE
# Make sure you have set 'AZURE_CONNECTION_STRING' in your environment.
AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_CONNECTION_STRING")

# --- ⚙️ Configuration ---
CONTAINER_NAME = 'train-first-25' # The Azure container with your images
OLLAMA_MODEL_NAME = "llava-phi3"  # The Ollama model to use for vision analysis
OUTPUT_CSV_PATH = "product_captions_ollama.csv"
TEST_OUTPUT_PATH = "test_captions_ollama.csv"
BATCH_SIZE = 10
TEST_LIMIT = 5 # Limit for test mode

# ------------------------------------
# 🔧 Core Ollama Captioning Function
# ------------------------------------

def check_ollama_model():
    """Checks if the Ollama server is running and if the model is available."""
    print("Checking connection to Ollama server...")
    try:
        OLLAMA_HOST = os.getenv("OLLAMA_HOST") 

# Pass the host to the client
        print(f"--- Attempting to connect with OLLAMA_HOST = '{OLLAMA_HOST}' ---")

# --- VALIDATION ---
        if not OLLAMA_HOST:
             print("🛑 ERROR: OLLAMA_HOST variable is empty or not set.")
             print("   Please check that your .env file is in the correct folder and saved correctly.")
        else:
          try:
        # This is where the connection happens
                   client = ollama.Client(host=OLLAMA_HOST)
                   models = client.list()
                   print("✅ SUCCESS: Connection established!")
                   print("   Available models:", models.get('models', 'None'))
        
          except Exception as e:
                  print(f"🛑 FAILED: The connection attempt failed.")
                  print(f"   Error details: {e}")

          client = ollama.Client(host=OLLAMA_HOST)
          models = client.list().get('models', [])
          model_names = [m['model'].split(':')[0] for m in models]

          if OLLAMA_MODEL_NAME not in model_names:
            print(f"🛑 WARNING: Model '{OLLAMA_MODEL_NAME}' not found in Ollama.")
            print(f"   Please run 'ollama pull {OLLAMA_MODEL_NAME}' in your terminal.")
            return False
        
          print(f"✅ Ollama server is running and model '{OLLAMA_MODEL_NAME}' is available.")
          return True
    except Exception as e:
        print("\n🛑 ERROR: Could not connect to the local Ollama server.")
        print("   Please make sure Ollama is running on your machine.")
        print(f"   Detail: {e}")
        return False

def generate_caption(images: List[Image.Image]) -> List[str]:
    """
    Generates structured product captions for a list of images using a local Ollama model.
    """
    captions = []
    
    # This structured prompt is sent with each image to the model
    analysis_instruction = (
        "You are a product catalog analyst. Analyze the image and extract these details:\n"
        "Product: [Name or Type]\nBrand: [Brand if visible]\nQuantity: [Numeric Value + Unit]\n"
        "Category: [Type like beverage, cleaning, snacks, etc.]\nPackaging: [Bottle, Box, Tube...]\n"
        "If something is unclear, leave it as 'Unknown'. Respond ONLY in this structured format."
    )

    # Process each image one by one
    for image in tqdm(images, desc="Generating captions with Ollama"):
        try:
            # Convert PIL image to base64 string for the API call
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

            # Send the request to the local Ollama server
            response = ollama.chat(
                model=OLLAMA_MODEL_NAME,
                messages=[
                    {
                        'role': 'user',
                        'content': analysis_instruction,
                        'images': [image_base64]
                    }
                ]
            )
            # Extract the text content from the response
            caption = response['message']['content'].strip()
            captions.append(caption)

        except Exception as e:
            tqdm.write(f"  [Error] Failed to generate caption: {e}")
            captions.append("Error generating caption") # Add placeholder on failure
    
    return captions

# ------------------------------------
# 🧪 TEST MODE FUNCTION 
# ------------------------------------
def run_test_mode():
    """Runs captioning on the first 5 images, saves results, and prints them."""
    if not check_ollama_model():
        return # Stop if Ollama isn't ready

    if not AZURE_STORAGE_CONNECTION_STRING:
        print("\n🛑 ERROR: AZURE_STORAGE_CONNECTION_STRING is not set. Please set it as an environment variable.")
        return

    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)
        container_client = blob_service_client.get_container_client(CONTAINER_NAME)
    except Exception as e:
        print(f"\n🛑 Connection Error: Failed to connect to Azure Blob Storage.")
        print(f"   Check your connection string and container name ('{CONTAINER_NAME}').")
        print(f"   Detail: {e}")
        return

    print(f"\nTesting captioning on the first {TEST_LIMIT} images...")
    
    # Get the first N image names from the container
    try:
        blob_names = [blob.name for blob in container_client.list_blobs() if blob.name.lower().endswith(('.jpg', '.jpeg', '.png'))][:TEST_LIMIT]
    except Exception as e:
        print(f"🛑 Could not list blobs from container '{CONTAINER_NAME}'. Please check permissions. Detail: {e}")
        return

    test_images: List[Image.Image] = []
    test_names: List[str] = []

    # Download images
    for blob_name in tqdm(blob_names, desc="Downloading test images"):
        try:
            blob_client = container_client.get_blob_client(blob=blob_name)
            download_stream = blob_client.download_blob()
            image_bytes = download_stream.readall()
            test_images.append(Image.open(BytesIO(image_bytes)).convert("RGB"))
            test_names.append(blob_name)
        except Exception as e:
            tqdm.write(f"  [Error] Failed to download {blob_name}: {e}")
            
    if not test_images:
        print("No images were successfully downloaded for testing.")
        return

    # Generate captions
    print("\nGenerating captions...")
    captions = generate_caption(test_images)
    
    # --- Collect Results and Save to CSV ---
    test_data = []
    for name, caption in zip(test_names, captions):
        test_data.append({
            'image_filename': name,
            'caption': caption,
            'model': OLLAMA_MODEL_NAME,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        })

    df_test = pd.DataFrame(test_data)
    df_test.to_csv(TEST_OUTPUT_PATH, index=False)
    
    # Print Results
    print(f"\n✅ Test results saved to: {TEST_OUTPUT_PATH}")
    print("\n--- Sample Test Results (Full Caption) ---")
    print(df_test.to_string())

# ------------------------------------
# ⚙️ MAIN AZURE PROCESSING LOOP
# ------------------------------------
def process_azure_container():
    """Manages connection, checkpointing, and batch processing for all images."""
    if not check_ollama_model():
        return # Stop if Ollama isn't ready
    
    if not AZURE_STORAGE_CONNECTION_STRING:
        print("\n🛑 ERROR: AZURE_STORAGE_CONNECTION_STRING is not set. Please set it as an environment variable.")
        return

    try:
        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)
        container_client = blob_service_client.get_container_client(CONTAINER_NAME)
    except Exception as e:
        print(f"\n🛑 Connection Error: Failed to connect to Azure Blob Storage.")
        print(f"   Check your connection string and container name ('{CONTAINER_NAME}'). Detail: {e}")
        return

    all_blob_names = [blob.name for blob in container_client.list_blobs() if blob.name.lower().endswith(('.jpg', '.jpeg', '.png'))]
    total_images = len(all_blob_names)
    processed_data = []
    
    # --- Recovery & Checkpoint Setup ---
    if os.path.exists(OUTPUT_CSV_PATH):
        print(f"\n✅ Recovery Mode: Loading checkpoint from {OUTPUT_CSV_PATH}")
        df_checkpoint = pd.read_csv(OUTPUT_CSV_PATH)
        processed_data = df_checkpoint.to_dict('records')
        processed_names = set(df_checkpoint['image_filename'].tolist())
        all_blob_names = [name for name in all_blob_names if name not in processed_names]
        print(f"   -> Found {len(processed_names)} captions already generated. Resuming with {len(all_blob_names)} remaining images...")
    else:
        print(f"\n⚡ Starting new inference job for {total_images} images.")

    # --- Batch Processing Loop ---
    for i in range(0, len(all_blob_names), BATCH_SIZE):
        batch_names = all_blob_names[i:i + BATCH_SIZE]
        batch_images: List[Image.Image] = []
        
        # Download images for the current batch
        print(f"\n--- Processing Batch {i//BATCH_SIZE + 1} ---")
        for blob_name in tqdm(batch_names, desc=f"Downloading batch"):
            try:
                blob_client = container_client.get_blob_client(blob=blob_name)
                image_bytes = blob_client.download_blob().readall()
                batch_images.append(Image.open(BytesIO(image_bytes)).convert("RGB"))
            except Exception as e:
                tqdm.write(f"  [Error] Failed to download {blob_name}: {e}. Skipping.")
                batch_images.append(None) 
                
        valid_images_names = [(img, name) for img, name in zip(batch_images, batch_names) if img is not None]
        images_to_process = [item[0] for item in valid_images_names]
        names_to_process = [item[1] for item in valid_images_names]
        
        if not images_to_process:
            continue
            
        captions = generate_caption(images_to_process)

        for name, caption in zip(names_to_process, captions):
            processed_data.append({
                'image_filename': name,
                'caption': caption,
                'model': OLLAMA_MODEL_NAME,
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
            })

        # --- Checkpoint (Save to CSV after every batch) ---
        df_checkpoint = pd.DataFrame(processed_data)
        try:
            df_checkpoint.to_csv(OUTPUT_CSV_PATH, index=False)
            tqdm.write(f"  [Checkpoint SUCCESS] Saved {len(df_checkpoint)} total records.")
        except Exception as e:
            tqdm.write(f"  [CRITICAL WRITE FAILURE] Could not save CSV: {e}")
            break

    print("\n🏁 Final processing complete.")
    print(f"Total unique captions generated: {len(pd.DataFrame(processed_data))}.")
    print(f"Output saved to: {OUTPUT_CSV_PATH}")

if __name__ == "__main__":
    # To run on a few test images, use this:
    run_test_mode()
    
    # To run on the entire Azure container, comment out the line above
    # and uncomment the line below:
    # process_azure_container()