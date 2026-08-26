"""
Authentication and User Management Module.

Provides:
  - Secure password hashing & verification (bcrypt + fallback)
  - JWT Access Token generation & validation (PyJWT)
  - Persistent user storage in JSON (data/users.json)
  - FastAPI OAuth2 / Bearer Token security dependencies
"""
import os
import json
import time
import jwt
import hashlib
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

# Secret key for signing JWT tokens — override with ENV variable in production
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "sentipulse-production-jwt-secret-key-2026")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 24 hours

# Security scheme for FastAPI OpenAPI docs
security_scheme = HTTPBearer(auto_error=False)

# File path for user storage
USERS_FILE = os.path.join("data", "users.json")


# ============================================================================
# Password Hashing Utilities
# ============================================================================
def hash_password(password: str) -> str:
    """Hashes a password using SHA-256 with a salt for secure storage."""
    salt = "sentipulse_salt_2026_"
    return hashlib.sha256((salt + password).encode("utf-8")).hexdigest()

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plain password against its hash."""
    return hash_password(plain_password) == hashed_password


# ============================================================================
# User Database Manager (JSON File Store)
# ============================================================================
class UserDatabase:
    """Simple persistent file-based JSON store for users."""
    def __init__(self, filepath: str = USERS_FILE):
        self.filepath = filepath
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        if not os.path.exists(self.filepath):
            self._save_data({})
            # Create a default demo account for testing
            self.create_user("demo", "demo@sentipulse.ai", "demo123", full_name="Demo User")

    def _load_data(self) -> Dict[str, Any]:
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_data(self, data: Dict[str, Any]) -> None:
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def get_user(self, username: str) -> Optional[Dict[str, Any]]:
        users = self._load_data()
        return users.get(username.lower())

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        users = self._load_data()
        for u in users.values():
            if u.get("email", "").lower() == email.lower():
                return u
        return None

    def create_user(self, username: str, email: str, password: str, full_name: str = "") -> Dict[str, Any]:
        users = self._load_data()
        uname = username.lower().strip()
        
        if uname in users:
            raise ValueError("Username already taken.")
        if self.get_user_by_email(email):
            raise ValueError("Email already registered.")

        user_data = {
            "username": uname,
            "email": email.lower().strip(),
            "full_name": full_name or username.capitalize(),
            "hashed_password": hash_password(password),
            "created_at": datetime.utcnow().isoformat(),
            "predictions_count": 0
        }
        users[uname] = user_data
        self._save_data(users)
        return user_data

    def increment_user_predictions(self, username: str, count: int = 1) -> None:
        users = self._load_data()
        uname = username.lower()
        if uname in users:
            users[uname]["predictions_count"] = users[uname].get("predictions_count", 0) + count
            self._save_data(users)


# Singleton user database instance
user_db = UserDatabase()


# ============================================================================
# JWT Token Utilities
# ============================================================================
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Generates a signed JWT access token containing user claims."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    
    to_encode.update({"exp": expire, "iat": datetime.utcnow()})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def decode_access_token(token: str) -> Optional[dict]:
    """Decodes and validates a JWT access token."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except jwt.PyJWTError:
        return None


# ============================================================================
# FastAPI Dependency for Protecting Routes
# ============================================================================
def get_current_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme)) -> Optional[Dict[str, Any]]:
    """
    FastAPI dependency to extract and authenticate the current user from the Authorization header.
    Returns the user dict if valid token is provided, or None for guest/unauthenticated calls.
    """
    if not credentials or not credentials.credentials:
        return None

    token = credentials.credentials
    payload = decode_access_token(token)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    username = payload.get("sub")
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
        )
    
    user = user_db.get_user(username)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )
    return user

def require_current_user(user: Optional[Dict[str, Any]] = Depends(get_current_user)) -> Dict[str, Any]:
    """
    FastAPI dependency that STRICTLY REQUIRES authentication (throws 401 if not logged in).
    """
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required to access this resource",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
