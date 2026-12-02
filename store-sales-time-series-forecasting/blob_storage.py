import os

from azure.core.exceptions import ResourceExistsError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContainerClient


def get_blob_container_client() -> ContainerClient:
    connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    account_url = os.getenv("AZURE_STORAGE_ACCOUNT_URL")
    container_name = os.getenv(
        "AZURE_STORAGE_CONTAINER_NAME", "demand-forecasting"
    )

    if connection_string:
        blob_service = BlobServiceClient.from_connection_string(connection_string)
    elif account_url:
        blob_service = BlobServiceClient(
            account_url=account_url, credential=DefaultAzureCredential()
        )
    else:
        raise ValueError(
            "Set AZURE_STORAGE_ACCOUNT_URL for Azure RBAC or "
            "AZURE_STORAGE_CONNECTION_STRING for local/development storage."
        )

    container = blob_service.get_container_client(container_name)

    if os.getenv("AZURE_STORAGE_CREATE_CONTAINER", "").lower() == "true":
        try:
            container.create_container()
        except ResourceExistsError:
            pass

    return container
