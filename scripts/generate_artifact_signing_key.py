"""Generate a high-entropy artifact signing secret without writing it to disk."""

from __future__ import annotations

import secrets


if __name__ == "__main__":
    print(secrets.token_urlsafe(48))
