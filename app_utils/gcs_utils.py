import os
from google.cloud import storage
from google.cloud.storage import transfer_manager
import tempfile


def download_gs_to_local(gs_uri: str, local_file_path: str) -> None:
    """Downloads a blob from Google Cloud Storage to a local file.

    Args:
        gs_uri (str): The Google Cloud Storage URI of the blob to download.
                      (e.g., "gs://your-bucket-name/path/to/your/file.txt")
        local_file_path (str): The local path where the file will be downloaded.
                               (e.g., "/tmp/downloaded_file.txt" or "downloaded_file.txt")

    Raises:
        ValueError: If the gs_uri is not in the expected format.
        Exception: If any other error occurs during the download process.
    """
    try:
        # Parse the bucket name and blob name from the GS URI
        # gs://bucket-name/path/to/object -> bucket-name, path/to/object
        path_parts = gs_uri.replace("gs://", "").split("/", 1)
        if len(path_parts) < 2:
            raise ValueError(
                "Invalid GS URI. It must include a bucket name and object path."
            )

        bucket_name = path_parts[0]
        blob_name = path_parts[1]

        if not blob_name:  # Handle cases like gs://bucket-name/
            raise ValueError("Invalid GS URI. Object path cannot be empty.")

        # Initialize the Google Cloud Storage client
        # This will use your default credentials (e.g., from gcloud auth application-default login)
        storage_client = storage.Client()

        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)

        local_dir = os.path.dirname(local_file_path)
        if local_dir and not os.path.exists(local_dir):
            os.makedirs(local_dir)
            print(f"Created local directory: {local_dir}")

        blob.download_to_filename(local_file_path)
        print(f"Successfully downloaded '{gs_uri}' to '{local_file_path}'")

    except ValueError as ve:
        print(f"ValueError: {ve}")
        raise
    except Exception as e:
        print(f"An error occurred: {e}")
        raise


def download_uri_list_to_local(uri_list, valid_file_types=None):
    """
    Downloads a list of Google Cloud Storage URIs to local files.
    Args:
        uri_list (list): A list of GCS URIs (strings) to download.
            Each URI can also be a list containing a single URI string.
        valid_file_types (list, optional): A list of allowed file extensions (e.g., ['wav', 'png']).
            If provided, a ValueError is raised if a file's extension
            is not in this list. Defaults to None.
    Returns:
        list: A list of local file paths where the URIs were downloaded.
    """
    # Create unique temporary directory
    temp_dir = tempfile.mkdtemp(prefix="gcs_downloads_")

    local_files = []
    for i, uri in enumerate(uri_list):
        if isinstance(uri, list) and len(uri) == 1:
            uri = uri[0]

        # Extract original filename from the URI
        original_filename = uri.split("/")[-1]
        file_ext = original_filename.split(".")[-1].lower()

        # Normalize valid_file_types to not have dots for comparison
        normalized_valid_types = None
        if valid_file_types is not None:
            normalized_valid_types = [
                ext.lstrip(".").lower() for ext in valid_file_types
            ]

        if (
            normalized_valid_types is not None
            and file_ext not in normalized_valid_types
        ):
            raise ValueError(
                f"File '{original_filename}' has extension '{file_ext}' but only these types are allowed: {valid_file_types}"
            )

        # Use temporary directory with original filename
        local_path = os.path.join(temp_dir, original_filename)
        download_gs_to_local(uri, local_path)
        local_files.append(local_path)

    return local_files, temp_dir


def upload_to_gcs(local_file_path: str, bucket_name: str):
    """
    Uploads a local file to a Google Cloud Storage bucket.

    Args:
        local_file_path (str): The path to the local file to upload.
        bucket_name (str): The name of the GCS bucket to upload to.
                           (e.g., "my-bucket")
    """
    try:
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)

        # Determine the blob name (name of the file in GCS)
        # This will use the base name of the local file path
        blob_name = os.path.basename(local_file_path)
        blob = bucket.blob(blob_name)
        print(f"Uploading {local_file_path} to gs://{bucket_name}/{blob_name}...")
        blob.upload_from_filename(local_file_path)

        print(
            f"File {local_file_path} uploaded successfully to gs://{bucket_name}/{blob_name}."
        )

    except FileNotFoundError:
        print(f"Error: Local file '{local_file_path}' not found.")
    except Exception as e:
        print(f"An error occurred: {e}")


def write_images_to_storage(results, bucket_name):
    """
    Saves image results locally, uploads them to a Google Cloud Storage bucket,
    and then removes the local files.

    Args:
        results (list): A list of image objects (e.g., PIL Image objects) that have a .save() method.
        bucket_name (str): The name of the GCS bucket to upload the images to.
    Returns:
        list: A list of GCS URIs for the uploaded images.
    """
    out_uris = []
    for i, obj in enumerate(results):
        out_fname = f"out_{i}.png"
        obj.save(out_fname)

        upload_to_gcs(out_fname, bucket_name)
        os.remove(out_fname)

        out_uris.append(f"gs://{bucket_name}/{out_fname}")

    return out_uris


def upload_files_from_disk_batch(file_paths, bucket_name, max_workers=10):
    """
    Upload files from /tmp
    """
    client = storage.Client()
    bucket = client.bucket(bucket_name)

    blob_names = [os.path.basename(path) for path in file_paths]

    try:
        results = transfer_manager.upload_many_from_filenames(
            bucket, file_paths, blob_name_prefix="", max_workers=max_workers
        )

        out_uris = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"Failed to upload {file_paths[i]}: {result}")
            else:
                out_uris.append(f"gs://{bucket_name}/{blob_names[i]}")

        return out_uris

    except Exception as e:
        print(f"Batch upload failed: {e}")
        return []
