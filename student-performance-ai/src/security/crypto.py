"""
src/security/crypto.py - AES-256-GCM Authenticated Encryption & KMS-Ready Key Provider.

Provides:
- AES-256-GCM encryption/decryption with a fresh 96-bit random nonce per operation.
- KeyProvider abstraction reading master keys from environment / KMS / Vault
  (never hardcoded secrets).
- Envelope key wrapping helpers and FieldEncryptor for sensitive academic fields.
"""

import base64
import os
from typing import Dict, Optional, Protocol, Union

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class CryptoError(Exception):
    """Raised when encryption, decryption, or key resolution fails."""


class KeyProvider(Protocol):
    """Interface for master/data key providers (Env, AWS KMS, HashiCorp Vault, etc.)."""

    def get_master_key(self) -> bytes:
        ...


class EnvMasterKeyProvider:
    """
    Reads a 256-bit (32-byte) master key from an environment variable
    (base64-encoded or 64-char hex). Never stores or hardcodes key material.
    """

    def __init__(self, env_var: str = "EDUTRACK_MASTER_KEY") -> None:
        self.env_var = env_var

    def get_master_key(self) -> bytes:
        raw = os.getenv(self.env_var, "").strip()
        if not raw:
            raise CryptoError(
                f"Master key environment variable '{self.env_var}' is not set."
            )
        # Support 64-char hex or standard/urlsafe base64
        if len(raw) == 64:
            try:
                key = bytes.fromhex(raw)
                if len(key) == 32:
                    return key
            except ValueError:
                pass
        try:
            key = base64.b64decode(raw)
        except Exception as exc:
            raise CryptoError(f"Invalid key encoding in '{self.env_var}'.") from exc
        if len(key) != 32:
            raise CryptoError(
                f"Master key must be 32 bytes (256 bits); got {len(key)} bytes."
            )
        return key


class EphemeralKeyProvider:
    """In-memory random 256-bit key provider intended for unit tests."""

    def __init__(self, key: Optional[bytes] = None) -> None:
        self._key = key if key is not None else AESGCM.generate_key(bit_length=256)
        if len(self._key) != 32:
            raise CryptoError("AES-256-GCM requires a 32-byte key.")

    def get_master_key(self) -> bytes:
        return self._key


def encrypt_aes_gcm(
    plaintext: Union[str, bytes],
    key: bytes,
    associated_data: Optional[bytes] = None,
) -> Dict[str, str]:
    """
    Encrypt plaintext with AES-256-GCM using a fresh 96-bit random nonce.

    Returns:
        Dict with base64-encoded 'alg', 'nonce', and 'ciphertext'.
    """
    if not isinstance(key, (bytes, bytearray)) or len(key) != 32:
        raise CryptoError("AES-256-GCM requires a 32-byte key.")

    data = plaintext.encode("utf-8") if isinstance(plaintext, str) else bytes(plaintext)
    nonce = os.urandom(12)  # 96-bit unique nonce per encryption
    aesgcm = AESGCM(bytes(key))
    ct = aesgcm.encrypt(nonce, data, associated_data)
    return {
        "alg": "AES-256-GCM",
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }


def decrypt_aes_gcm(
    payload: Dict[str, str],
    key: bytes,
    associated_data: Optional[bytes] = None,
) -> bytes:
    """
    Decrypt and authenticate an AES-256-GCM payload produced by `encrypt_aes_gcm`.
    Raises CryptoError on tampered ciphertext, wrong key, or wrong AAD.
    """
    if not isinstance(key, (bytes, bytearray)) or len(key) != 32:
        raise CryptoError("AES-256-GCM requires a 32-byte key.")
    if not isinstance(payload, dict) or "nonce" not in payload or "ciphertext" not in payload:
        raise CryptoError("Malformed encrypted payload.")

    try:
        nonce = base64.b64decode(payload["nonce"])
        ct = base64.b64decode(payload["ciphertext"])
        aesgcm = AESGCM(bytes(key))
        return aesgcm.decrypt(nonce, ct, associated_data)
    except (InvalidTag, ValueError) as exc:
        raise CryptoError("Authentication/decryption failed.") from exc


class FieldEncryptor:
    """
    Envelope-ready helper for encrypting/decrypting sensitive strings at rest.
    """

    def __init__(self, key_provider: KeyProvider) -> None:
        self._key_provider = key_provider

    def encrypt_str(self, value: str, context: Optional[str] = None) -> Dict[str, str]:
        aad = context.encode("utf-8") if context else None
        return encrypt_aes_gcm(value, self._key_provider.get_master_key(), associated_data=aad)

    def decrypt_str(self, payload: Dict[str, str], context: Optional[str] = None) -> str:
        aad = context.encode("utf-8") if context else None
        raw = decrypt_aes_gcm(payload, self._key_provider.get_master_key(), associated_data=aad)
        return raw.decode("utf-8")

    def generate_wrapped_data_key(self) -> Dict[str, str]:
        """Generate a fresh 256-bit DEK and wrap it with the master KEK."""
        dek = AESGCM.generate_key(bit_length=256)
        return encrypt_aes_gcm(dek, self._key_provider.get_master_key(), associated_data=b"dek-wrap")

    def unwrap_data_key(self, wrapped_dek: Dict[str, str]) -> bytes:
        """Unwrap a DEK previously wrapped by `generate_wrapped_data_key`."""
        return decrypt_aes_gcm(wrapped_dek, self._key_provider.get_master_key(), associated_data=b"dek-wrap")
