from unittest.mock import Mock

import pytest

import blob_storage


def test_uses_default_azure_credential_without_creating_container(monkeypatch) -> None:
    credential = object()
    container = Mock()
    service = Mock()
    service.get_container_client.return_value = container
    blob_service_client = Mock(return_value=service)
    default_credential = Mock(return_value=credential)
    monkeypatch.setattr(blob_storage, "BlobServiceClient", blob_service_client)
    monkeypatch.setattr(blob_storage, "DefaultAzureCredential", default_credential)
    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_URL", "https://example.blob.core.windows.net")
    monkeypatch.delenv("AZURE_STORAGE_CREATE_CONTAINER", raising=False)

    result = blob_storage.get_blob_container_client()

    assert result is container
    default_credential.assert_called_once_with()
    blob_service_client.assert_called_once_with(
        account_url="https://example.blob.core.windows.net",
        credential=credential,
    )
    service.get_container_client.assert_called_once_with("demand-forecasting")
    container.create_container.assert_not_called()


def test_requires_explicit_storage_configuration(monkeypatch) -> None:
    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_URL", raising=False)

    with pytest.raises(ValueError, match="Set AZURE_STORAGE_ACCOUNT_URL"):
        blob_storage.get_blob_container_client()
